"""Tests for the deterministic policy engine (no AI calls). Run: pytest"""
from expense_pipeline.models import AIAnalysis, Claim, Decision, Document
from expense_pipeline.rules import decide


def claim(amount=20.0, description="Lunch during the workday"):
    return Claim(id=1, employee="Ana", submitted_date="2026-12-01", amount_eur=amount,
                 description=description, document="d.pdf")


def doc(total=20.0):
    return Document(file_name="d.pdf", text="...", sha256="abc", total_eur=total)


def ai(category="meal", total=20.0, **overrides):
    data = dict(
        line_items=[{"description": "x", "amount_eur": total, "category": category}],
        category=category, document_total_eur=total, is_credit_note=False, contains_alcohol=False,
        is_personal_expense=False, business_purpose="clear", is_client_meal=False, client_name=None,
        transport_type="none", taxi_is_business=None, nights=None, max_price_per_night_eur=None,
        description_matches_document=True, notes="",
    )
    data.update(overrides)
    return AIAnalysis(**data)


def run(c, d, a, dup_claims=()):
    return decide(c, d, a, [], list(dup_claims))


def test_meal_within_limit_approved():
    assert run(claim(), doc(), ai()).decision == Decision.APPROVED


def test_meal_over_limit_rejected():
    assert run(claim(40), doc(40), ai(total=40)).decision == Decision.REJECTED


def test_client_meal_limit_80():
    a = ai(total=60, is_client_meal=True, client_name="Omega Ltd")
    assert run(claim(60), doc(60), a).decision == Decision.APPROVED
    a = ai(total=95, is_client_meal=True, client_name="Delta Ltd")
    assert run(claim(95), doc(95), a).decision == Decision.REJECTED


def test_alcohol_rejected_even_if_cheap():
    assert run(claim(), doc(), ai(contains_alcohol=True)).decision == Decision.REJECTED


def test_amount_mismatch_manual_review():
    assert run(claim(30), doc(10), ai(total=10)).decision == Decision.MANUAL_REVIEW


def test_duplicate_manual_review():
    assert run(claim(), doc(), ai(), dup_claims=[2]).decision == Decision.MANUAL_REVIEW


def test_credit_note_manual_review():
    r = run(claim(-20), doc(-20), ai(category="equipment", total=-20, is_credit_note=True))
    assert r.decision == Decision.MANUAL_REVIEW


def test_purchase_limit_200_inclusive():
    assert run(claim(200), doc(200), ai("equipment", 200)).decision == Decision.APPROVED
    assert run(claim(201), doc(201), ai("equipment", 201)).decision == Decision.MANUAL_REVIEW


def test_accommodation_per_night():
    a = ai("accommodation", 300, nights=2, max_price_per_night_eur=150)
    assert run(claim(300), doc(300), a).decision == Decision.REJECTED


def test_category_is_largest_line_item_total():
    a = ai("equipment", 530)
    a.line_items = [
        {"description": "laptop", "amount_eur": 400, "category": "equipment"},
        {"description": "license", "amount_eur": 100, "category": "software"},
        {"description": "setup", "amount_eur": 30, "category": "services"},
    ]
    a = AIAnalysis.model_validate(a.model_dump())
    assert run(claim(530), doc(530), a).category == "equipment"


def test_ai_failure_goes_to_manual_review():
    assert run(claim(), doc(), None).decision == Decision.MANUAL_REVIEW


def test_unclear_purpose_manual_review():
    assert run(claim(), doc(), ai(business_purpose="unclear")).decision == Decision.MANUAL_REVIEW


def sentences(text):
    return [part for part in text.replace("? ", ". ").split(". ") if part.strip()]


# --- Taxi rule (policy 2) ---------------------------------------------------------------

def taxi(is_business, **kw):
    return ai("transport", 12, transport_type="taxi", taxi_is_business=is_business, **kw)


def test_business_taxi_approved():
    r = run(claim(12, "Taxi to client meeting"), doc(12), taxi(True))
    assert r.decision == Decision.APPROVED


def test_non_business_taxi_rejected_even_if_purpose_unclear():
    a = taxi(False, business_purpose="unclear", notes="Ride on Saturday at 03:10 to a residential area.")
    r = run(claim(12, "Taxi, business meeting"), doc(12), a)
    assert r.decision == Decision.REJECTED
    assert "03:10" in r.reasoning


def test_taxi_without_business_assessment_goes_to_manual_review():
    assert run(claim(12), doc(12), taxi(None)).decision == Decision.MANUAL_REVIEW


# --- Meal limit on meal items of any document (policy 1) --------------------------------

def hotel(dinner):
    a = ai("accommodation", 120 + dinner, nights=1, max_price_per_night_eur=110)
    data = a.model_dump()
    data["line_items"] = [
        {"description": "Single room, 1 night", "amount_eur": 110, "category": "accommodation"},
        {"description": "Dinner, hotel restaurant", "amount_eur": dinner, "category": "meal"},
        {"description": "Parking", "amount_eur": 10, "category": "transport"},
    ]
    return AIAnalysis.model_validate(data)


def test_hotel_with_small_dinner_approved():
    r = run(claim(140), doc(140), hotel(20))
    assert r.decision == Decision.APPROVED and r.category == "accommodation"


def test_hotel_with_dinner_over_meal_limit_rejected():
    r = run(claim(170), doc(170), hotel(50))
    assert r.decision == Decision.REJECTED


# --- Reasoning length -------------------------------------------------------------------

def test_reasoning_has_at_most_two_sentences_even_with_long_notes():
    long_notes = "First observation. Second observation. Third one."
    cases = [
        ai(business_purpose="unclear", notes=long_notes),
        ai(contains_alcohol=True, notes=long_notes),
        ai("other", notes=long_notes),
        taxi(False, notes=long_notes),
    ]
    for a in cases:
        total = a.document_total_eur
        r = run(claim(total), doc(total), a)
        assert len(sentences(r.reasoning)) <= 2, r.reasoning
