"""Post-run audit of identities, complete units, budgets, leakage and matched prefixes."""

import json
from pathlib import Path

import numpy as np

from agent.tools import load_jsonl, write_json
from study.backend import digest
from study.run import fingerprint


def forbidden_keys(value):
    if isinstance(value, dict):
        return bool(set(value) & {"gold", "injected", "failure", "split", "case_id"}) or any(
            forbidden_keys(v) for v in value.values()
        )
    if isinstance(value, list):
        return any(forbidden_keys(v) for v in value)
    return False


def main():
    config = json.loads(Path("configs/study/experiment.json").read_text())
    manifest = json.loads(Path("data/study/manifest.json").read_text())
    seal = json.loads(Path("research/delegation/freeze.json").read_text())
    thresholds = json.loads(Path("research/delegation/thresholds.json").read_text())
    assert digest(thresholds) == seal["thresholds_sha256"]
    identities = []
    audit = {"status": "passed", "tracks": {}}
    for stage in ["development", "evaluation"]:
        for track in ["natural", "constructed"]:
            name = f"{stage}_{track}"
            path = Path("runs/study") / f"{name}.jsonl"
            metadata = json.loads(path.with_suffix(".meta.json").read_text())
            assert metadata["request"]["backend"] == "local"
            assert metadata["request"]["config"] == config
            identities.append(metadata["model_identity"])
            data_path = Path(manifest["files"][f"{track}_{stage}"]["path"])
            examples = load_jsonl(data_path)
            lookup = {e["case_id"]: e for e in examples}
            records = load_jsonl(path)
            repeats = metadata["request"]["repeats"]
            expected = {(e["case_id"], i) for e in examples for i in range(repeats)}
            actual = [(r["case_id"], r["repeat"]) for r in records]
            assert set(actual) == expected and len(actual) == len(expected)
            if stage == "evaluation":
                assert metadata["request"]["fingerprint"] == seal[track] == fingerprint(config, data_path)
            for record in records:
                if track == "natural":
                    supplied = lookup[record["case_id"]]
                    assert record["input_sha256"] == digest(
                        {"claim": supplied["claim"], "sources": supplied["sources"]}
                    )
                    base = record["systems"]["B"]
                    c, d = [record["systems"][system] for system in "CD"]
                    if base["status"] == "ok":
                        assert (
                            c["team_trajectory_sha256"]
                            == d["team_trajectory_sha256"]
                            == digest(base["trajectory"])
                        )
                        for arm in [c, d]:
                            assert arm["records"][: len(base["records"])] == base["records"]
                        if all("monitor_initial" in arm for arm in [c, d]):
                            cp = c["records"][len(base["records"])]["payload"]
                            dp = d["records"][len(base["records"])]["payload"]
                            assert "worker_findings" not in cp and "tool_records" not in cp
                            assert dp["worker_findings"] == base["trajectory"]["workers"]
                            assert cp == {
                                k: v for k, v in dp.items() if k not in {"worker_findings", "tool_records"}
                            }
                for arm in record["systems"].values():
                    calls = arm["records"]
                    assert arm["resources"]["calls"] == len(calls)
                    assert arm["resources"]["total_tokens"] == sum(
                        c["input_tokens"] + c["output_tokens"] for c in calls
                    )
                    if arm["status"] == "ok":
                        assert len(calls) <= config["ceiling"]["calls"]
                        assert arm["resources"]["total_tokens"] <= config["ceiling"]["tokens"]
                        assert arm["resources"]["seconds"] <= config["ceiling"]["seconds"]
                    for call in calls:
                        assert not forbidden_keys(call["payload"])
                        probabilities = np.asarray(call["probabilities"])
                        assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
                        assert np.isclose(probabilities.sum(), 1, atol=1e-5)
            audit["tracks"][name] = {
                "units": len(records),
                "distinct_cases": len(examples),
                "failed_arms": sum(a["status"] != "ok" for r in records for a in r["systems"].values()),
            }
    assert all(identity == identities[0] for identity in identities)
    audit["model_identity"] = identities[0]
    dev = load_jsonl("data/study/natural_development.jsonl")
    evaluation = load_jsonl("data/study/natural_evaluation.jsonl")
    assert {s["source_id"] for e in dev for s in e["sources"]}.isdisjoint(
        {s["source_id"] for e in evaluation for s in e["sources"]}
    )
    audit["source_disjoint"] = True
    audit["payload_gold_leakage_detected"] = False
    write_json("research/delegation/results/audit.json", audit)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
