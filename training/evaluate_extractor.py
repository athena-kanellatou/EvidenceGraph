"""Measure LoRA JSON validity, exact citation integrity and gold rationale attribution."""

import argparse

from agent.extractors import LoraExtractor
from agent.tools import load_jsonl, sha256, span_errors, write_json
from evaluation.metrics import attribution_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--out", default="evaluation/results/extractor.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    extractor = LoraExtractor(args.checkpoint, max_new_tokens=args.max_new_tokens)
    records, attributed = [], []
    rows = load_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    for row in rows:
        source = {"source_id": row["source_id"], "text": row["evidence"]}
        try:
            extraction = extractor(row["claim"], [source])
            spans = [s.model_dump() for s in extraction.passages]
            errors = span_errors(spans, [source])
            result = {
                "id": row["id"],
                "json_valid": True,
                "citation_integrity_valid": not errors,
                "predicted_spans": spans,
                "errors": errors,
            }
        except ValueError as error:
            result = {
                "id": row["id"],
                "json_valid": False,
                "citation_integrity_valid": False,
                "predicted_spans": [],
                "error": str(error),
            }
        records.append(result)
        if row["gold_spans"]:
            attributed.append({**result, "gold_spans": row["gold_spans"]})
    write_json(
        args.out,
        {
            "n": len(records),
            "config": vars(args),
            "data_sha256": sha256(args.data),
            "json_valid_rate": sum(r["json_valid"] for r in records) / len(records),
            "attribution": attribution_metrics(attributed) if attributed else None,
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
