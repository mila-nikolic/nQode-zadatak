"""Retry behaviour of GeminiAnalyzer, with a fake client (no network). Run: pytest"""
import pytest

try:  # the SDK uses httpx2 in newer versions, httpx in older ones
    import httpx2 as httpx
except ImportError:
    import httpx

from expense_pipeline import ai
from expense_pipeline.ai import GeminiAnalyzer, RateLimiter
from expense_pipeline.models import Claim, Document

VALID_JSON = """{"line_items": [], "category": "meal", "document_total_eur": 10, "is_credit_note": false,
"contains_alcohol": false, "is_personal_expense": false, "business_purpose": "clear", "is_client_meal": false,
"client_name": null, "transport_type": "none", "taxi_is_business": null, "nights": null,
"max_price_per_night_eur": null, "description_matches_document": true, "notes": "ok"}"""


class FakeModels:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return type("Response", (), {"text": VALID_JSON})()


def analyzer(failures):
    a = GeminiAnalyzer.__new__(GeminiAnalyzer)  # skip __init__: no real client / API key
    a.client = type("Client", (), {"models": FakeModels(failures)})()
    a.model, a.limiter, a.max_retries = "test", RateLimiter(rpm=10_000), 4
    return a


CLAIM = Claim(id=1, employee="Ana", submitted_date="2026-12-01", amount_eur=10, description="x", document="d.pdf")
DOC = Document(file_name="d.pdf", text="TOTAL 10.00 EUR", sha256="abc", total_eur=10)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(ai.time, "sleep", lambda seconds: None)


def test_network_errors_are_retried():
    a = analyzer([httpx.ConnectError("reset"), httpx.ReadTimeout("timeout")])
    assert a.analyze(CLAIM, DOC, "policy").category == "meal"
    assert a.client.models.calls == 3


def test_permanent_api_error_is_not_retried():
    from google.genai import errors
    a = analyzer([errors.ClientError(401, {"error": {"message": "bad key"}})])
    with pytest.raises(errors.ClientError):
        a.analyze(CLAIM, DOC, "policy")
    assert a.client.models.calls == 1
