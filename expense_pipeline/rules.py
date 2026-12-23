"""Deterministic policy engine.

The AI extracts facts (AIAnalysis); this module applies the expense policy to those facts
and to checks done in code (duplicates, credit notes, amount match). Hard limits live here,
so the AI can never approve something the policy forbids.
"""
from collections import defaultdict
from typing import Optional

from .models import AIAnalysis, Claim, Decision, Document, Result

MEAL_LIMIT = 30.00
CLIENT_MEAL_LIMIT = 80.00
NIGHT_LIMIT = 120.00
PURCHASE_LIMIT = 200.00  # equipment, software, services: <= 200 approved, > 200 manual review
AMOUNT_TOLERANCE = 0.01


def first_sentence(text: str) -> str:
    """First sentence of a model note, without the final period, so reasoning stays at most two sentences."""
    text = " ".join(text.split())
    for end in (". ", "! ", "? "):
        if end in text:
            text = text.split(end, 1)[0]
    return text.rstrip(".!? ")


def meal_total(analysis: AIAnalysis) -> float:
    return sum(item.amount_eur for item in analysis.line_items if item.category == "meal")


def category_from_line_items(analysis: AIAnalysis) -> str:
    """Category with the largest total amount (policy rule), computed in code from the AI's line items."""
    if not analysis.line_items:
        return analysis.category
    totals: dict[str, float] = defaultdict(float)
    for item in analysis.line_items:
        totals[item.category] += abs(item.amount_eur)
    return max(totals, key=totals.get)


def decide(
    claim: Claim,
    document: Document,
    analysis: Optional[AIAnalysis],
    duplicate_of: list[str],
    duplicate_claim_ids: list[int],
) -> Result:
    # --- AI unavailable or failed: never guess, send to a human -------------------------
    if analysis is None:
        amount = document.total_eur if document.total_eur is not None else claim.amount_eur
        return _result(claim, "other", amount, Decision.MANUAL_REVIEW,
                       "Automatic analysis failed for this document. "
                       "Reviewer should check the document and categorize the claim manually.")

    category = category_from_line_items(analysis)
    doc_amount = document.total_eur if document.total_eur is not None else analysis.document_total_eur
    amount = doc_amount

    # --- Checks done in code, independent of the AI --------------------------------------
    if duplicate_claim_ids or duplicate_of:
        others = ", ".join(f"claim {i}" for i in duplicate_claim_ids) or ", ".join(duplicate_of)
        return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                       f"The same document was submitted more than once (also in {others}). "
                       "Reviewer should check whether this expense was already reimbursed.")

    if amount < 0 or analysis.is_credit_note:
        return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                       f"This is a credit note (refund of {abs(amount):.2f} EUR). "
                       "Reviewer should check which original expense it reduces and adjust that reimbursement.")

    if document.total_eur is not None and abs(document.total_eur - analysis.document_total_eur) > AMOUNT_TOLERANCE:
        return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                       f"Parsed total ({document.total_eur:.2f} EUR) and AI-read total "
                       f"({analysis.document_total_eur:.2f} EUR) differ. Reviewer should read the document total.")

    if abs(claim.amount_eur - doc_amount) > AMOUNT_TOLERANCE:
        return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                       f"Claimed amount ({claim.amount_eur:.2f} EUR) does not match the document "
                       f"({doc_amount:.2f} EUR). Reviewer should ask the employee which amount is correct.")

    # --- Rules that need AI judgment -----------------------------------------------------
    note = first_sentence(analysis.notes)
    note_s = f" {note}." if note else ""  # model note as a second sentence
    note_p = f" ({note[:1].lower() + note[1:]})" if note else ""  # model note inside the first sentence

    if analysis.contains_alcohol:
        return _result(claim, category, amount, Decision.REJECTED,
                       f"The document contains alcohol, which is not reimbursed.{note_s}")

    if analysis.transport_type == "taxi" and analysis.taxi_is_business is False:
        return _result(claim, category, amount, Decision.REJECTED,
                       f"Taxi is reimbursed only for business, and this ride does not look like business.{note_s}")

    if analysis.is_personal_expense or analysis.business_purpose == "not_business":
        return _result(claim, category, amount, Decision.REJECTED,
                       f"This looks like a personal expense, which is not reimbursed.{note_s}")

    if analysis.business_purpose == "unclear" or not analysis.description_matches_document:
        return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                       f"The business purpose is not clear{note_p}. "
                       "Reviewer should ask the employee what the expense was for.")

    # --- Meal limit also applies to meal items on other documents (e.g. hotel dinner) ----
    meals = meal_total(analysis)
    meal_ok_note = ""
    if category != "meal" and meals > 0:
        limit = CLIENT_MEAL_LIMIT if analysis.is_client_meal and analysis.client_name else MEAL_LIMIT
        if meals > limit:
            return _result(claim, category, amount, Decision.REJECTED,
                           f"The meal items on this document total {meals:.2f} EUR, "
                           f"over the {limit:.0f} EUR meal limit.")
        meal_ok_note = f" The {meals:.2f} EUR meal on the same document is within the {limit:.0f} EUR meal limit."

    # --- Category limits (numbers checked in code) ---------------------------------------
    if category == "meal":
        if analysis.is_client_meal:
            if not analysis.client_name:
                return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                               "Client meal without a client name. Reviewer should ask which client attended.")
            if amount > CLIENT_MEAL_LIMIT:
                return _result(claim, category, amount, Decision.REJECTED,
                               f"Client meal ({analysis.client_name}) of {amount:.2f} EUR is over "
                               f"the {CLIENT_MEAL_LIMIT:.0f} EUR limit.")
            return _result(claim, category, amount, Decision.APPROVED,
                           f"Client meal with {analysis.client_name}, {amount:.2f} EUR is within "
                           f"the {CLIENT_MEAL_LIMIT:.0f} EUR limit.")
        if amount > MEAL_LIMIT:
            return _result(claim, category, amount, Decision.REJECTED,
                           f"Meal of {amount:.2f} EUR is over the {MEAL_LIMIT:.0f} EUR limit "
                           "for meals without a client.")
        return _result(claim, category, amount, Decision.APPROVED,
                       f"Meal of {amount:.2f} EUR is within the {MEAL_LIMIT:.0f} EUR limit.")

    if category == "transport":
        if analysis.transport_type == "taxi" and analysis.taxi_is_business is not True:
            return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                           "Could not confirm that this taxi ride was for business. "
                           "Reviewer should check the reason, day and time of the ride.")
        kind = {"public": "Public transport", "taxi": "Business taxi ride"}.get(analysis.transport_type, "Transport")
        detail = meal_ok_note or note_s
        return _result(claim, category, amount, Decision.APPROVED,
                       f"{kind} with a clear business purpose is approved by policy.{detail}")

    if category == "accommodation":
        per_night = analysis.max_price_per_night_eur
        if per_night is None and analysis.nights:
            per_night = amount / analysis.nights
        if per_night is None:
            return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                           "Could not determine the price per night. Reviewer should check the hotel invoice.")
        if per_night > NIGHT_LIMIT:
            return _result(claim, category, amount, Decision.REJECTED,
                           f"Room price of {per_night:.2f} EUR per night is over the {NIGHT_LIMIT:.0f} EUR limit.")
        return _result(claim, category, amount, Decision.APPROVED,
                       f"Room price of {per_night:.2f} EUR per night is within the {NIGHT_LIMIT:.0f} EUR limit."
                       f"{meal_ok_note}")

    if category in ("equipment", "software", "services"):
        if amount > PURCHASE_LIMIT:
            return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                           f"{category.capitalize()} of {amount:.2f} EUR is over {PURCHASE_LIMIT:.0f} EUR. "
                           "Reviewer should confirm the purchase was needed and pre-approved.")
        return _result(claim, category, amount, Decision.APPROVED,
                       f"{category.capitalize()} of {amount:.2f} EUR is within the {PURCHASE_LIMIT:.0f} EUR limit."
                       f"{meal_ok_note}")

    return _result(claim, category, amount, Decision.MANUAL_REVIEW,
                   f"No policy rule covers this kind of expense{note_p}. "
                   "Reviewer should decide whether it is reimbursable.")


def _result(claim: Claim, category: str, amount: float, decision: Decision, reasoning: str) -> Result:
    return Result(id=claim.id, category=category, amount_eur=round(amount, 2),
                  decision=decision, reasoning=" ".join(reasoning.split()))
