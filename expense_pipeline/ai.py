"""AI step: Gemini reads the claim + document and returns structured facts (AIAnalysis).

Includes a simple rate limiter, retries with exponential backoff for temporary
errors (HTTP 429 / 5xx) and an on-disk cache so re-runs do not spend requests.
"""
import hashlib
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from .models import AIAnalysis, Claim, Document

log = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are an assistant that checks employee expense claims for Example Ltd.
Read the company expense policy, the claim submitted by the employee and the text of the attached document.
Extract the facts as JSON. Do NOT make the final approval decision; the facts will be checked by code.

Guidelines:
- Assign every line item exactly one category: {categories}.
  meal = food and drinks; transport = tickets, taxi, city passes, parking;
  accommodation = hotel nights; equipment = hardware and physical devices;
  software = licenses and subscriptions; services = work done by others, room/venue rental,
  printing, translation, courses and training, coworking; other = anything else.
- "category" is the category with the largest total amount across line items.
- Amounts are in EUR. Credit notes have negative amounts.
- contains_alcohol: true if any item is beer, wine, spirits, brandy, cocktails etc.
- is_personal_expense: true if the items are clearly for private use (e.g. games, consumer
  entertainment) even if the claim says otherwise.
- business_purpose: "clear" if the claim description and document together show an obvious work reason;
  "unclear" if the description is vague (e.g. "misc", "expenses") or the items are generic/unnamed;
  "not_business" if evidence points to a private purpose (e.g. a taxi at night on a weekend
  to a residential area, consumer goods unrelated to the job).
- taxi_is_business (taxi rides only, otherwise null): true only if the claim states a business reason
  AND the ride details (day of the week, time, route) make that reason plausible; false otherwise,
  e.g. a ride at night on a weekend. Mention the day and time in notes.
- is_client_meal / client_name: only from what the claim states.
- For hotels, give the number of nights and the highest room price per night (room only).
- description_matches_document: false if the claim describes something different from the document.
- notes: one short, neutral sentence for a human reviewer.

EXPENSE POLICY:
{policy}

CLAIM:
{claim}

DOCUMENT ({file_name}):
{document}
"""


def _network_errors() -> tuple[type[BaseException], ...]:
    """Transport-level errors (connection reset, timeout...) of the HTTP clients the SDK may use.

    Depending on the google-genai version this is httpx, httpx2 or requests, so all are checked.
    """
    import importlib

    errors: list[type[BaseException]] = [ConnectionError, TimeoutError]
    for module, names in (("httpx", ["TransportError"]), ("httpx2", ["TransportError"]),
                          ("requests", ["ConnectionError", "Timeout"])):
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        if module == "requests":
            mod = mod.exceptions
        errors.extend(getattr(mod, name) for name in names if hasattr(mod, name))
    return tuple(errors)


NETWORK_ERRORS = _network_errors()


class Analyzer(Protocol):
    def analyze(self, claim: Claim, document: Document, policy: str) -> AIAnalysis: ...


def build_prompt(claim: Claim, document: Document, policy: str) -> str:
    from .models import CATEGORIES
    return PROMPT_TEMPLATE.format(
        categories=", ".join(CATEGORIES),
        policy=policy,
        claim=claim.model_dump_json(indent=2),
        file_name=document.file_name,
        document=document.text,
    )


class RateLimiter:
    """Keeps calls at or below `rpm` requests per minute."""

    def __init__(self, rpm: int):
        self.min_interval = 60.0 / rpm
        self._last = 0.0

    def wait(self) -> None:
        delay = self._last + self.min_interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


class GeminiAnalyzer:
    def __init__(self, api_key: str, model: str, rpm: int, max_retries: int = 6):
        from google import genai  # imported here so --mock works without the package

        # v1beta: needed for "-latest" model aliases and JSON-schema structured output
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        self.model = model
        self.limiter = RateLimiter(rpm)
        self.max_retries = max_retries

    def analyze(self, claim: Claim, document: Document, policy: str) -> AIAnalysis:
        from google.genai import errors, types

        prompt = build_prompt(claim, document, policy)
        config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=AIAnalysis,
        )
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self.limiter.wait()
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                return AIAnalysis.model_validate_json(response.text)
            except errors.APIError as e:
                last_error = e
                if e.code not in (429, 500, 502, 503, 504):
                    raise  # e.g. 400/401/403: retrying will not help
                wait = _retry_delay(e, attempt)
                log.warning("Claim %s: HTTP %s, retry %d/%d in %.0fs",
                            claim.id, e.code, attempt, self.max_retries, wait)
                time.sleep(wait)
            except NETWORK_ERRORS as e:
                last_error = e  # connection reset, timeout...: temporary, same backoff as 5xx
                wait = _retry_delay(e, attempt)
                log.warning("Claim %s: network error (%s), retry %d/%d in %.0fs",
                            claim.id, type(e).__name__, attempt, self.max_retries, wait)
                time.sleep(wait)
            except (ValidationError, json.JSONDecodeError, TypeError) as e:
                last_error = e  # malformed answer: ask again
                log.warning("Claim %s: invalid AI response (%s), retry %d/%d",
                            claim.id, type(e).__name__, attempt, self.max_retries)
        raise RuntimeError(f"AI analysis failed after {self.max_retries} attempts: {last_error}")


def _retry_delay(error: Exception, attempt: int) -> float:
    """Use the server's suggested retry delay if present, otherwise exponential backoff."""
    match = re.search(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)s", str(error), re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1
    return min(60.0, 2 ** attempt) + random.uniform(0, 1)


def cache_key(claim: Claim, document: Document, policy: str) -> str:
    """Changes whenever the prompt (incl. policy, claim and document text) or the response schema changes."""
    schema = json.dumps(AIAnalysis.model_json_schema(), sort_keys=True)
    prompt = build_prompt(claim, document, policy)
    return hashlib.sha256((prompt + schema).encode("utf-8")).hexdigest()[:16]


class CachedAnalyzer:
    """Stores each AI analysis on disk, keyed by claim id + hash of prompt and schema."""

    def __init__(self, inner: Analyzer, cache_dir: Path):
        self.inner = inner
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, claim: Claim, document: Document, policy: str) -> AIAnalysis:
        path = self.cache_dir / f"claim_{claim.id}_{cache_key(claim, document, policy)}.json"
        if path.exists():
            try:
                return AIAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
            except ValidationError:
                path.unlink()
        analysis = self.inner.analyze(claim, document, policy)
        path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
        return analysis


class MockAnalyzer:
    """Offline fallback with keyword heuristics. Used only with --mock, when the AI service is unavailable."""

    KEYWORDS = [
        ("accommodation", ["room, 1 night", "single room", "hotel room"]),
        ("transport", ["ticket", "taxi", "ride:", "monthly pass", "bus", "train"]),
        ("software", ["license", "plan, monthly", "subscription"]),
        ("equipment", ["laptop", "monitor", "keyboard", "mouse", "controller", "headset"]),
        ("meal", ["soup", "pasta", "salad", "steak", "beer", "brandy", "pastry", "lunch", "dinner", "bass"]),
        ("services", ["rental", "printing", "translation", "course", "day pass", "services"]),
    ]

    def analyze(self, claim: Claim, document: Document, policy: str) -> AIAnalysis:
        text = document.text.lower()
        category = next((c for c, words in self.KEYWORDS if any(w in text for w in words)), "other")
        total = document.total_eur if document.total_eur is not None else claim.amount_eur
        desc = claim.description.lower()
        vague = desc.strip() in {"misc", "expenses"} or "item 1" in text
        is_taxi = "taxi" in text
        nights = text.count("1 night") or None
        return AIAnalysis(
            line_items=[{"description": claim.description, "amount_eur": total, "category": category}],
            category=category,
            document_total_eur=total,
            is_credit_note="credit note" in text,
            contains_alcohol=any(w in text for w in ["beer", "brandy", "wine"]),
            is_personal_expense=any(w in text for w in ["game", "video game"]),
            business_purpose="unclear" if vague else "clear",
            is_client_meal="client" in desc and category == "meal",
            client_name=desc.split("client,")[-1].strip() if "client," in desc else None,
            transport_type=("taxi" if is_taxi else "public") if category == "transport" else "none",
            taxi_is_business=("saturday" not in text and "sunday" not in text) if is_taxi else None,
            nights=nights if category == "accommodation" else None,
            max_price_per_night_eur=(total / nights) if category == "accommodation" and nights else None,
            description_matches_document=True,
            notes="Mock analysis (keyword heuristics), no AI model was called.",
        )
