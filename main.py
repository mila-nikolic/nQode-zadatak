"""AI pipeline for expense processing.

Usage:
    python main.py                 # real AI (Gemini), key from .env / GEMINI_API_KEY
    python main.py --mock          # offline fallback without an AI model
    python main.py --limit 5       # process only the first 5 claims (for testing)
"""
import argparse
import csv
import logging
import os
import sys
from collections import Counter
from pathlib import Path

from expense_pipeline.ai import CachedAnalyzer, GeminiAnalyzer, MockAnalyzer
from expense_pipeline.loader import find_duplicates, load_claims, load_document, load_policy
from expense_pipeline.models import Claim
from expense_pipeline.rules import decide

DEFAULT_MODEL = "gemini-flash-lite-latest"
RESULT_COLUMNS = ["id", "category", "amount_eur", "decision", "reasoning"]

log = logging.getLogger("pipeline")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Process expense claims with AI.")
    p.add_argument("--claims", default="claims.csv", type=Path)
    p.add_argument("--documents", default="documents", type=Path)
    p.add_argument("--policy", default="policy.md", type=Path)
    p.add_argument("--output", default="results.csv", type=Path)
    p.add_argument("--cache", default=".cache", type=Path, help="AI responses are cached here")
    p.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    p.add_argument("--rpm", default=12, type=int, help="max AI requests per minute (free tier: 15)")
    p.add_argument("--limit", type=int, help="process only the first N claims")
    p.add_argument("--mock", action="store_true", help="use keyword heuristics instead of the AI model")
    return p.parse_args()


def build_analyzer(args: argparse.Namespace):
    if args.mock:
        log.warning("MOCK mode: no AI model is used.")
        return MockAnalyzer()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set. Put it in a .env file or run with --mock.")
    return CachedAnalyzer(GeminiAnalyzer(api_key, args.model, args.rpm), args.cache / args.model)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    args = parse_args()

    claims = load_claims(args.claims)
    if args.limit:
        claims = claims[: args.limit]
    policy = load_policy(args.policy)
    documents = {c.document: load_document(args.documents / c.document) for c in claims}
    duplicate_files = find_duplicates(documents)

    # Claims that point to the same document (same file name or identical content).
    claims_by_content: dict[str, list[int]] = {}
    for c in claims:
        claims_by_content.setdefault(documents[c.document].sha256, []).append(c.id)

    analyzer = build_analyzer(args)
    results = []
    for i, claim in enumerate(claims, 1):
        document = documents[claim.document]
        analysis = _analyze_safely(analyzer, claim, document, policy)
        same_doc_claims = [cid for cid in claims_by_content[document.sha256] if cid != claim.id]
        result = decide(claim, document, analysis, duplicate_files.get(claim.document, []), same_doc_claims)
        results.append(result)
        log.info("[%d/%d] claim %s -> %s (%s, %.2f EUR)", i, len(claims), claim.id,
                 result.decision.value, result.category, result.amount_eur)

    write_results(results, args.output)
    counts = Counter(r.decision.value for r in results)
    log.info("Saved %d results to %s: %s", len(results), args.output, dict(counts))


def _analyze_safely(analyzer, claim: Claim, document, policy: str):
    """One failing document must not stop the whole run: it goes to manual review instead."""
    try:
        return analyzer.analyze(claim, document, policy)
    except Exception as e:  # noqa: BLE001 - deliberate: log and continue
        log.error("Claim %s: AI analysis failed: %s", claim.id, e)
        return None


def write_results(results, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "id": r.id,
                "category": r.category,
                "amount_eur": f"{r.amount_eur:.2f}",
                "decision": r.decision.value,
                "reasoning": r.reasoning,
            })


if __name__ == "__main__":
    main()
