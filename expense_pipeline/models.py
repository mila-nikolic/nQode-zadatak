"""Data models shared by the pipeline."""
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["meal", "transport", "accommodation", "equipment", "software", "services", "other"]
CATEGORIES: tuple[str, ...] = Category.__args__  # type: ignore[attr-defined]


class Decision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class Claim(BaseModel):
    id: int
    employee: str
    submitted_date: str
    amount_eur: float
    description: str
    document: str


class Document(BaseModel):
    """A PDF document after deterministic parsing (no AI)."""
    file_name: str
    text: str
    sha256: str
    total_eur: Optional[float] = None  # TOTAL line parsed with a regex, used to cross-check the AI


class LineItem(BaseModel):
    description: str
    amount_eur: float
    category: Category


class AIAnalysis(BaseModel):
    """Structured facts the AI model extracts from one claim + its document.

    The model reports facts and judgments; the final decision is made by rules.py.
    """
    line_items: list[LineItem]
    category: Category = Field(description="Category of the line items with the largest total amount")
    document_total_eur: float = Field(description="TOTAL amount printed on the document, in EUR")
    is_credit_note: bool
    contains_alcohol: bool = Field(description="Any line item is an alcoholic drink (beer, wine, brandy...)")
    is_personal_expense: bool = Field(description="The purchase is clearly for private use, not for work")
    business_purpose: Literal["clear", "unclear", "not_business"] = Field(
        description="clear: claim + document show an obvious business reason; "
                    "unclear: vague description or generic items, a human must ask; "
                    "not_business: evidence points to a private purpose")
    is_client_meal: bool
    client_name: Optional[str] = Field(description="Client name if stated in the claim")
    transport_type: Literal["public", "taxi", "other", "none"] = Field(
        description="public = bus, train, tram, metro, airport shuttle, city pass; none = not transport")
    taxi_is_business: Optional[bool] = Field(
        description="Only for taxi rides, else null. true only if the claim states a business reason AND the "
                    "ride details (day, time, route) make that reason plausible")
    nights: Optional[int] = Field(description="Number of hotel nights, if accommodation")
    max_price_per_night_eur: Optional[float] = Field(description="Highest room price per night")
    description_matches_document: bool = Field(description="The claim description is consistent with the document")
    notes: str = Field(description="One short sentence with the most important observation, for a human reader")


class Result(BaseModel):
    id: int
    category: Category
    amount_eur: float
    decision: Decision
    reasoning: str
