"""Export claim-level evaluation from candidate-document labels; no gold in retrieval input."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agent.tools import load_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--out", default="data/processed/benchmark.jsonl")
    args = parser.parse_args()
    grouped = defaultdict(list)
    for row in load_jsonl(args.data):
        grouped[row["claim_key"]].append(row)
    benchmark = []
    for rows in grouped.values():
        labels = {r["label"] for r in rows if r["label"] != "insufficient_evidence"}
        if len(labels) > 1:
            continue  # mixed evidence needs a richer gold schema
        benchmark.append(
            {
                "id": rows[0]["claim_id"],
                "claim": rows[0]["claim"],
                "label": next(iter(labels)) if labels else "insufficient_evidence",
                "gold_spans": [span for r in rows for span in r["gold_spans"]],
            }
        )
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in benchmark))
    print(json.dumps({"out": args.out, "rows": len(benchmark)}))


if __name__ == "__main__":
    main()
