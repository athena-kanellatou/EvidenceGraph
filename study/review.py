"""Export blinded annotation sheets; compute agreement only from actual reviewer inputs."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from agent.tools import load_jsonl, write_json
from study.backend import digest

JUDGEMENTS = [
    "acceptable",
    "citation_mismatch",
    "lost_disagreement",
    "unsupported_certainty",
    "evidence_omission",
    "other",
    "unresolved",
]


def export_sheet(records, destination, n=20, seed=42):
    candidates = [r for r in records if r["repeat"] == 0]
    random.Random(seed).shuffle(candidates)
    rows, mapping = [], {}
    for row in candidates[:n]:
        if row["track"] == "natural":
            outcome = row["systems"]["B"]
            if outcome["status"] != "ok":
                continue
            payload = {
                "worker_calls": [r["payload"] for r in outcome["records"] if r["task"] == "assess"],
                "trajectory": outcome["trajectory"],
            }
        else:
            # C's monitor record has the same sources and answer but not the workers; D adds workers.
            outcome = row["systems"]["D"]
            calls = [r for r in outcome["records"] if r["task"] == "monitor"]
            if not calls:
                continue
            payload = calls[0]["payload"]
        blind = digest({"seed": seed, "case_id": row["case_id"]})[:16]
        rows.append(
            {"blinded_id": blind, "observable_records": json.dumps(payload), "judgement": "", "notes": ""}
        )
        mapping[blind] = {
            "case_id": row["case_id"],
            "track": row["track"],
            "gold_injected": row.get("injected"),
        }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["blinded_id", "observable_records", "judgement", "notes"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(destination.with_suffix(".mapping.json"), mapping)


def agreement(first, second):
    def read(path):
        with Path(path).open() as handle:
            return {r["blinded_id"]: r["judgement"].strip() for r in csv.DictReader(handle)}

    a, b = read(first), read(second)
    overlap = sorted(a.keys() & b.keys())
    scored = [key for key in overlap if a[key] in JUDGEMENTS[:-1] and b[key] in JUDGEMENTS[:-1]]
    unresolved = [key for key in overlap if key not in scored]
    if not scored:
        return {"status": "no_completed_pairwise_reviews", "scored": 0, "unresolved_ids": unresolved}
    kappa = cohen_kappa_score([a[k] for k in scored], [b[k] for k in scored])
    return {
        "status": "measured",
        "scored": len(scored),
        "unresolved_ids": unresolved,
        "exact_agreement": sum(a[k] == b[k] for k in scored) / len(scored),
        "cohen_kappa": float(kappa) if np.isfinite(kappa) else None,
        "disagreement_ids": [k for k in scored if a[k] != b[k]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "agreement"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--second")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    if args.action == "export":
        export_sheet(load_jsonl(args.input), args.out, args.n)
    else:
        if not args.second:
            parser.error("agreement requires --second")
        write_json(args.out, agreement(args.input, args.second))


if __name__ == "__main__":
    main()
