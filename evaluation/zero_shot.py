"""Small stratified, reproducible zero-shot LLM comparison on human-labelled evidence."""

import argparse
import json
import random
from pathlib import Path

import joblib
import torch

from agent.classifiers import LocalZeroShotClassifier
from agent.state import LABELS
from agent.tools import load_jsonl, sha256, write_json
from evaluation.metrics import classification_metrics
from training.train_classifier import probability_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="evaluation/results/zero_shot.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    rows = load_jsonl(args.data)
    selected = []
    for label in LABELS:
        candidates = [r for r in rows if r["label"] == label]
        selected.extend(rng.sample(candidates, min(args.per_class, len(candidates))))
    classifier = LocalZeroShotClassifier(args.model)
    predictions = [classifier.predict(r["claim"], r["evidence"]) for r in selected]
    encoder_records = {
        r["id"]: r for r in json.loads(Path("evaluation/results/test_predictions.json").read_text())
    }
    encoder = [
        {
            "label": encoder_records[r["id"]]["label"],
            "probabilities": encoder_records[r["id"]]["probabilities"],
        }
        for r in selected
    ]
    baseline = joblib.load("models/classifier/tfidf.joblib")
    raw = baseline.predict_proba([r["claim"] + " [SEP] " + r["evidence"] for r in selected])
    order = [list(baseline.classes_).index(label) for label in LABELS]
    gold = [r["label"] for r in selected]
    write_json(
        args.out,
        {
            "status": "measured",
            "config": vars(args),
            "n": len(selected),
            "data_sha256": sha256(args.data),
            "model_commit": getattr(classifier.model.config, "_commit_hash", None),
            "zero_shot_llm": classification_metrics(gold, predictions),
            "fine_tuned_encoder_same_subset": classification_metrics(gold, encoder),
            "tfidf_same_subset": classification_metrics(gold, probability_predictions(raw[:, order])),
            "records": [{"id": r["id"], "gold": r["label"], **p} for r, p in zip(selected, predictions)],
            "limitations": [
                "Small balanced subset; not representative of the full class distribution.",
                "Zero-shot means no task examples or parameter updates for this baseline.",
                "Probabilities are normalized over A/B/C next-token logits only.",
                "One fixed prompt and one small open model; no provider sweep.",
            ],
        },
    )


if __name__ == "__main__":
    main()
