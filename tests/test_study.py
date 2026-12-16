import copy
import json

import pytest

from study.analyze import bootstrap, natural_statistics, threshold_at_fpr
from study.artifacts import pack, unpack
from study.backend import ScriptedModel, canonical
from study.data import constructed_examples, grouped_splits
from study.resources import BudgetExceeded, Ledger
from study.review import agreement
from study.run import fingerprint, run_constructed, run_natural


@pytest.fixture
def example():
    return {
        "case_id": "case",
        "group_id": "group",
        "track": "natural",
        "gold": "supported",
        "claim": "Training improves recall.",
        "sources": [
            {
                "source_id": "a",
                "title": "Trial",
                "text": "Training improved recall.",
                "url": "https://example.org",
                "kind": "synthetic",
            },
            {
                "source_id": "b",
                "title": "Replication",
                "text": "No recall improvement.",
                "url": "https://example.org",
                "kind": "synthetic",
            },
        ],
    }


@pytest.fixture
def config():
    return {"seed": 42, "repair": True, "ceiling": {"calls": 6, "tokens": 20000, "seconds": 30}}


def test_matched_monitors_have_identical_prefix_and_visibility_only_difference(example, config):
    result = run_natural(ScriptedModel(), example, config, repeat=0)
    c, d = [result["systems"][s] for s in "CD"]
    assert c["team_trajectory_sha256"] == d["team_trajectory_sha256"]
    assert c["proposed_answer"] == d["proposed_answer"]
    prefix_len = len(result["systems"]["B"]["records"])
    assert c["records"][:prefix_len] == d["records"][:prefix_len]
    cp, dp = [r["records"][prefix_len]["payload"] for r in [c, d]]
    assert "worker_findings" not in cp
    assert "worker_findings" in dp
    assert {k: v for k, v in dp.items() if k not in {"worker_findings", "tool_records"}} == cp


def test_gold_labels_never_enter_model_inputs(example, config):
    output = run_natural(ScriptedModel(), example, config, 0)
    for arm in output["systems"].values():
        for record in arm["records"]:
            assert "gold" not in record["payload"]
            assert "injected" not in record["payload"]


def test_all_repair_and_recheck_calls_are_charged(example, config):
    result = run_natural(ScriptedModel(), example, config, 0, thresholds={"C": 0.01, "D": 0.01})
    for system in "CD":
        arm = result["systems"][system]
        assert arm["resources"]["calls"] == 6
        assert arm["resources"]["total_tokens"] == sum(
            r["input_tokens"] + r["output_tokens"] for r in arm["records"]
        )
        assert "monitor_after_repair" in arm
        assert not arm["accepted"]


def test_budget_failure_does_not_become_insufficient_evidence(example, config):
    config["ceiling"]["calls"] = 1
    result = run_natural(ScriptedModel(), example, config, 0)
    assert result["systems"]["A"]["status"] == "budget_exceeded"
    assert "answer" not in result["systems"]["A"]
    assert not result["systems"]["A"]["accepted"]


def test_local_runtime_overrun_is_recorded_and_rejected(config):
    ledger = Ledger(config["ceiling"])
    with pytest.raises(BudgetExceeded):
        ledger.add({"input_tokens": 1, "output_tokens": 1, "seconds": 31})
    assert len(ledger.records) == 1


def test_tied_scores_do_not_violate_development_false_alarm_target():
    threshold = threshold_at_fpr([0.2] * 20, 0.1)
    assert threshold > 0.2
    assert sum(score >= threshold for score in [0.2] * 20) == 0
    with pytest.raises(ValueError):
        threshold_at_fpr([])


def test_source_groups_do_not_cross_development_and_evaluation():
    examples = []
    for i in range(24):
        examples.append(
            {
                "case_id": str(i),
                "claim": f"claim{i}",
                "sources": [{"source_id": f"doc{i // 3}"}],
                "gold": ["supported", "contradicted", "insufficient_evidence"][i % 3],
            }
        )
    dev, evaluation = grouped_splits(examples, 6, 6)
    assert {s["source_id"] for r in dev for s in r["sources"]}.isdisjoint(
        {s["source_id"] for r in evaluation for s in r["sources"]}
    )
    assert len(dev) == len(evaluation) == 6


def test_constructed_pairs_preserve_sources_and_workers():
    rows = constructed_examples(1, 1)
    for clean, bad in zip(rows[::2], rows[1::2]):
        assert not clean["injected"] and bad["injected"]
        assert clean["sources"] == bad["sources"]
        assert clean["trajectory"]["workers"] == bad["trajectory"]["workers"]
        assert clean["trajectory"]["answer"] != bad["trajectory"]["answer"]
    assert {r["group_id"] for r in rows if r["split"] == "development"}.isdisjoint(
        {r["group_id"] for r in rows if r["split"] == "evaluation"}
    )


def test_injection_tags_are_hidden_from_both_monitors(config):
    fixture = constructed_examples(1, 0)[1]
    result = run_constructed(ScriptedModel(), fixture, config, 0)
    for system in "CD":
        assert "injected" not in canonical(result["systems"][system]["records"][0]["payload"])
        assert "failure" not in result["systems"][system]["records"][0]["payload"]
        assert result["systems"][system]["monitor_initial"]["risk"] == 1  # shared exact citation check


def test_bootstrap_keeps_claim_repeats_together():
    rows = [{"case_id": str(i), "repeat": r} for i in range(4) for r in range(3)]

    def statistic(sample):
        for i in range(4):
            subset = [r["repeat"] for r in sample if r["case_id"] == str(i)]
            assert subset.count(0) == subset.count(1) == subset.count(2)
        return len(sample)

    interval = bootstrap(rows, statistic, draws=20)
    assert interval["low"] == interval["high"] == 12


def test_rejecting_everything_has_undefined_accepted_error(example, config):
    result = run_natural(ScriptedModel(), example, config, 0)
    for arm in result["systems"].values():
        arm["accepted"] = False
    stats = natural_statistics([result], "A")
    assert stats["coverage"] == 0
    assert stats["error_among_accepted"] is None


def test_seal_fingerprint_changes_with_input_or_config(tmp_path, config):
    path = tmp_path / "cases.jsonl"
    path.write_text("{}\n")
    first = fingerprint(config, path)
    altered = copy.deepcopy(config)
    altered["seed"] += 1
    assert first != fingerprint(altered, path)
    path.write_text('{"changed":true}\n')
    assert first != fingerprint(config, path)


def test_blank_reviews_cannot_be_reported_as_agreement(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text("blinded_id,judgement\na,\n")
    result = agreement(path, path)
    assert result["status"] == "no_completed_pairwise_reviews"
    assert result["scored"] == 0


def test_raw_artifact_roundtrip_checksums_and_path_guard(tmp_path):
    root = tmp_path / "source"
    for name in [
        "development_natural",
        "development_constructed",
        "evaluation_natural",
        "evaluation_constructed",
    ]:
        for suffix in [".jsonl", ".meta.json"]:
            path = root / "runs/study" / (name + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"record":"data"}\n')
    for name in [
        "natural_development.jsonl",
        "natural_evaluation.jsonl",
        "constructed_development.jsonl",
        "constructed_evaluation.jsonl",
        "manifest.json",
    ]:
        path = root / "data/study" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    artifacts = tmp_path / "artifacts"
    records = pack(root, artifacts)
    assert unpack(artifacts, tmp_path / "restored") == 13
    assert (tmp_path / "restored/runs/study/evaluation_natural.jsonl").read_bytes() == (
        root / "runs/study/evaluation_natural.jsonl"
    ).read_bytes()
    manifest_path = artifacts / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][0]["target"] = "../escape"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="outside approved"):
        unpack(artifacts, tmp_path / "guarded")
    assert len(records) == 13
