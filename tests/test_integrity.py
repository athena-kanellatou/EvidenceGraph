import pytest

from agent.classifiers import checked_prediction
from agent.tools import rank_sources, span_errors
from evaluation.metrics import attribution_metrics, classification_metrics

SOURCE = {
    "source_id": "a",
    "title": "Trial",
    "text": "Café: no effect.",
    "url": "https://example.org",
    "kind": "synthetic",
}


def test_unicode_offsets_use_characters():
    assert span_errors([{"source_id": "a", "quote": "no effect", "start": 6, "end": 16}], [SOURCE])
    assert not span_errors([{"source_id": "a", "quote": "no effect", "start": 6, "end": 15}], [SOURCE])


@pytest.mark.parametrize(
    "patch",
    [{"source_id": "other"}, {"quote": "yes effect"}, {"start": -1}, {"end": 1000}, {"start": 10, "end": 2}],
)
def test_forged_spans_are_rejected(patch):
    span = {"source_id": "a", "quote": SOURCE["text"], "start": 0, "end": len(SOURCE["text"])}
    assert span_errors([{**span, **patch}], [SOURCE])


@pytest.mark.parametrize(
    "probs,label",
    [
        ([0.8, 0.8, 0.1], "supported"),
        ([float("nan"), 0.2, 0.8], "supported"),
        ([-0.1, 0.2, 0.9], "insufficient_evidence"),
        ([0.9, 0.05, 0.05], "contradicted"),
    ],
)
def test_invalid_probabilities_fail_closed(probs, label):
    with pytest.raises(ValueError):
        checked_prediction({"label": label, "probabilities": probs})


def test_wrong_paper_fails_attribution_even_with_matching_text():
    result = attribution_metrics(
        [
            {
                "citation_integrity_valid": True,
                "gold_spans": [{"source_id": "gold", "start": 0, "end": 10}],
                "predicted_spans": [{"source_id": "wrong", "start": 0, "end": 10}],
            }
        ]
    )
    assert result["citation_integrity_rate"] == 1
    assert result["gold_span_overlap_precision"] == 0
    assert result["gold_span_overlap_recall"] == 0


def test_fixed_label_macro_f1_includes_absent_classes():
    result = classification_metrics(["supported"], [{"label": "supported", "probabilities": [1, 0, 0]}])
    assert result["macro_f1"] == pytest.approx(1 / 3)
    assert result["brier_multiclass"] == 0
    assert result["ece_10_bins"] == 0
    assert len(result["confusion_matrix"]) == 3


def test_empty_retrieval_and_duplicate_identity():
    assert rank_sources("unrelated", [], 3) == []
    assert rank_sources("unrelated", [SOURCE], 3) == []
    with pytest.raises(ValueError, match="unique"):
        rank_sources("trial", [SOURCE, SOURCE], 3)
