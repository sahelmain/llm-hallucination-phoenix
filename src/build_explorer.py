"""Refresh the self-contained explorer from the paper's scored CSV. Standard library only."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/evaluated_results_worddet_latest_19608.csv"
REPORT = ROOT / "reports/explorer.html"
MODELS = ("mistral:7b", "llama3:8b", "phi3:mini")
TEMPLATES = ("factual_direct", "strict_abstain", "concise_factual", "chain_of_thought")
CLARITY = ("factual_clear", "unclear")
START = '<script type="application/json" id="results">'
END = '</script>'


def summarize(rows):
    """Pool the two prompt variants for each model, template and category."""
    seen = set()
    categories = {}
    totals = defaultdict(Counter)
    for row in rows:
        item, category = row["item_id"], row["category"]
        model, template, clarity = row["model"], row["template"], row["prompt_type"]
        key = (item, model, template, clarity)
        if not item or not category or categories.setdefault(item, category) != category:
            raise ValueError(f"Missing or inconsistent item or category for {key}")
        if model not in MODELS or template not in TEMPLATES or clarity not in CLARITY:
            raise ValueError(f"Unknown experiment condition for {key}")
        if row["repetition"] != "0" or key in seen:
            raise ValueError(f"Expected exactly one generation per condition for {key}")
        if row["hallucinated"] not in ("0", "1"):
            raise ValueError(f"Invalid label for {key}")
        seen.add(key)
        counts = totals[category, template, model]
        counts["answers"] += 1
        counts["flagged"] += int(row["hallucinated"])
        counts["words"] += len(row["output"].split())

    expected = len(categories) * len(MODELS) * len(TEMPLATES) * len(CLARITY)
    if not expected or len(seen) != expected:
        raise ValueError(f"Incomplete study matrix ({len(seen)}/{expected} answers)")
    return [
        {"category": category, "template": template, "model": model, **counts}
        for (category, template, model), counts in sorted(totals.items())
    ]


def refresh(html, results):
    """Replace only the embedded JSON, leaving the UI and styles untouched."""
    if html.count(START) != 1 or END not in html.split(START, 1)[1]:
        raise ValueError("Missing or ambiguous results script")
    prefix, remainder = html.split(START)
    _, suffix = remainder.split(END, 1)
    records = ",\n".join(json.dumps(row) for row in results).replace("<", "\\u003c")
    return f"{prefix}{START}\n[\n{records}\n]\n{END}{suffix}"


if __name__ == "__main__":
    with SOURCE.open(encoding="utf-8", newline="") as source:
        results = summarize(csv.DictReader(source))
    updated = refresh(REPORT.read_text(encoding="utf-8"), results)
    REPORT.write_text(updated, encoding="utf-8")
    print(f"Updated {REPORT.name} from {sum(row['answers'] for row in results):,} answers")
