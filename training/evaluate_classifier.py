"""Evaluate a saved encoder on an untouched JSONL split."""

import argparse

from agent.classifiers import HFClassifier
from agent.tools import load_jsonl, sha256, write_json
from evaluation.metrics import classification_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--out", default="evaluation/results/reevaluation.json")
    args = parser.parse_args()
    classifier = HFClassifier(args.checkpoint)
    rows = load_jsonl(args.data)
    result = classification_metrics(
        [r["label"] for r in rows], [classifier.predict(r["claim"], r["evidence"]) for r in rows]
    )
    write_json(args.out, {"checkpoint": args.checkpoint, "data_sha256": sha256(args.data), **result})


if __name__ == "__main__":
    main()
