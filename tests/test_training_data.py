from training.prepare_scifact import claim_key, pairs


def test_scifact_label_mapping_and_gold_offsets():
    corpus = {
        1: {"title": "A", "abstract": ["First.", "No improvement."]},
        2: {"title": "B", "abstract": ["Unrelated."]},
    }
    claims = [
        {
            "id": 7,
            "claim": "Training helps.",
            "cited_doc_ids": [1, 2],
            "evidence": {"1": [{"label": "CONTRADICT", "sentences": [1]}]},
        }
    ]
    rows = pairs(claims, corpus)
    assert [r["label"] for r in rows] == ["contradicted", "insufficient_evidence"]
    span = rows[0]["gold_spans"][0]
    assert rows[0]["evidence"][span["start"] : span["end"]] == "No improvement."
    assert rows[1]["gold_spans"] == []
    assert claim_key("TRAINING helps!") == claim_key("Training helps.")
