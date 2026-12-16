"""Metrics include absent classes and explicitly distinguish integrity from attribution."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from agent.classifiers import checked_prediction
from agent.state import LABELS


def classification_metrics(gold, predictions, bins=10):
    if not gold or len(gold) != len(predictions):
        raise ValueError("Need equally sized non-empty gold and prediction arrays")
    predictions = [checked_prediction(p) for p in predictions]
    probs = np.asarray([p["probabilities"] for p in predictions])
    labels = [p["label"] for p in predictions]
    indices = np.asarray([LABELS.index(y) for y in gold])
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == indices
    ece = 0.0
    for i in range(bins):
        mask = (confidence >= i / bins) & ((confidence < (i + 1) / bins) if i < bins - 1 else confidence <= 1)
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    return {
        "n": len(gold),
        "label_order": LABELS,
        "accuracy": accuracy_score(gold, labels),
        "macro_f1": f1_score(gold, labels, labels=LABELS, average="macro", zero_division=0),
        "per_class": classification_report(gold, labels, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(gold, labels, labels=LABELS).tolist(),
        "ece_10_bins": ece,
        "brier_multiclass": float(((probs - np.eye(3)[indices]) ** 2).sum(axis=1).mean()),
        "calibration_note": "Raw model probabilities; ECE is descriptive, not calibrated certainty.",
    }


def attribution_metrics(rows):
    """Gold span attribution requires the right source AND overlap with an annotated span.

    Each item: predicted_spans, gold_spans, citation_integrity_valid.
    NEI items should be evaluated separately, because they have no positive gold rationale.
    """
    if not rows:
        raise ValueError("Empty attribution benchmark")
    hits = total = retrieved = 0
    for row in rows:
        gold = row["gold_spans"]
        if not gold:
            raise ValueError("Attribution metrics require positive gold rationales")
        for pred in row["predicted_spans"]:
            total += 1
            hits += int(
                any(
                    pred["source_id"] == g["source_id"]
                    and max(pred["start"], g["start"]) < min(pred["end"], g["end"])
                    for g in gold
                )
            )
        for g in gold:
            retrieved += int(
                any(
                    p["source_id"] == g["source_id"] and max(p["start"], g["start"]) < min(p["end"], g["end"])
                    for p in row["predicted_spans"]
                )
            )
    return {
        "n": len(rows),
        "citation_integrity_rate": float(np.mean([r["citation_integrity_valid"] for r in rows])),
        "gold_span_overlap_precision": hits / max(1, total),
        "gold_span_overlap_recall": retrieved / sum(len(r["gold_spans"]) for r in rows),
        "note": "Span overlap is a permissive proxy, not semantic entailment; whole abstracts inflate it.",
    }
