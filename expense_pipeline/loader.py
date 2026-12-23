"""Loading claims, PDF documents and the policy. Deterministic, no AI."""
import csv
import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from .models import Claim, Document

TOTAL_RE = re.compile(r"TOTAL\s*\n?\s*(-?\d+(?:[.,]\d{1,2})?)\s*EUR", re.IGNORECASE)


def load_claims(path: Path) -> list[Claim]:
    with open(path, encoding="utf-8", newline="") as f:
        return [Claim.model_validate(row) for row in csv.DictReader(f)]


def load_policy(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_document(path: Path) -> Document:
    reader = PdfReader(path)
    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    match = TOTAL_RE.search(text)
    total = float(match.group(1).replace(",", ".")) if match else None
    # Hash of the normalized text: catches the same invoice even if the PDF was re-exported.
    normalized = re.sub(r"\s+", " ", text).lower()
    return Document(
        file_name=path.name,
        text=text,
        sha256=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        total_eur=total,
    )


def find_duplicates(documents: dict[str, Document]) -> dict[str, list[str]]:
    """Map each file name to the other file names with identical content (same bytes)."""
    by_hash: dict[str, list[str]] = {}
    for name, doc in documents.items():
        by_hash.setdefault(doc.sha256, []).append(name)
    return {
        name: [other for other in names if other != name]
        for names in by_hash.values() if len(names) > 1
        for name in names
    }
