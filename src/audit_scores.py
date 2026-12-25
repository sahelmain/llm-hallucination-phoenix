"""Compare deterministic reference parsing with the saved study labels, read-only."""

import csv
from pathlib import Path

if __package__:
    from .reference_scoring import deterministic_judge_row
else:
    from reference_scoring import deterministic_judge_row

STUDY = Path(__file__).resolve().parents[1] / "data/evaluated_results_worddet_latest_19608.csv"


def audit(rows):
    total = published = added = removed = 0
    changed_items = set()
    for row in rows:
        before = int(row["hallucinated"])
        if before not in (0, 1):
            raise ValueError(f"Invalid published label for item {row['item_id']}")
        after = int(deterministic_judge_row(row)[0] == "unfaithful")
        total += 1
        published += before
        if before != after:
            changed_items.add(row["item_id"])
            added += after
            removed += before
    return {
        "rows": total,
        "published_flags": published,
        "current_flags": published + added - removed,
        "added": added,
        "removed": removed,
        "changed_items": len(changed_items),
    }


if __name__ == "__main__":
    with STUDY.open(encoding="utf-8", newline="") as source:
        result = audit(csv.DictReader(source))
    n = result["rows"]
    print(f"Saved outputs: {n:,}")
    for label, key in (("Published flags", "published_flags"), ("Current flags", "current_flags")):
        print(f"{label}: {result[key]:,} ({result[key] / n:.2%})")
    print(f"Flags added: {result['added']}, removed: {result['removed']}")
    print(f"Questions with at least one changed label: {result['changed_items']}")
