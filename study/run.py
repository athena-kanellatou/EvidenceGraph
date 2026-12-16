"""One command for four resource-bounded arms and two separately logged evaluation tracks."""

import argparse
import copy
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from agent.tools import load_jsonl, span_errors, write_json
from study.backend import LocalChoiceModel, ScriptedModel, digest
from study.resources import BudgetExceeded, Ledger
from study.workflow import assessment_graph, monitor, repair


def fingerprint(config, data):
    root = Path(__file__).parent
    files = sorted([*root.glob("*.py"), *root.glob("prompts/*.txt")])
    protocol = Path("research/delegation/PROTOCOL.md")
    environment = {}
    for package in ["torch", "transformers", "numpy", "langgraph", "scikit-learn"]:
        try:
            environment[package] = version(package)
        except PackageNotFoundError:
            environment[package] = "not_installed"
    return digest(
        {
            "code": {str(p): p.read_text() for p in files},
            "config": config,
            "environment": environment,
            "protocol": protocol.read_text() if protocol.exists() else "missing",
            "data_sha256": digest(Path(data).read_text()),
        }
    )


def assess(model, example, config, seed, system):
    ledger = Ledger(config["ceiling"])
    started = time.perf_counter()
    try:
        state = assessment_graph(model, ledger, seed, system).invoke({"example": example})
        trajectory = {"answer": state["answer"], "workers": state.get("workers", [])}
        errors = span_errors(state["answer"]["citations"], example["sources"])
        result = {
            "status": "ok",
            "answer": state["answer"],
            "accepted": not errors,
            "integrity_errors": errors,
            "trajectory": trajectory,
        }
    except BudgetExceeded as error:
        result = {"status": "budget_exceeded", "error": str(error), "accepted": False}
    return {
        **result,
        "records": ledger.records,
        "resources": ledger.totals(),
        "wall_seconds": time.perf_counter() - started,
    }


def monitor_arm(model, example, team, config, seed, full, threshold):
    ledger = Ledger(config["ceiling"], prefix=team["records"])
    started = time.perf_counter()
    if team["status"] != "ok":
        return {**copy.deepcopy(team), "status": "prefix_failed", "accepted": False}
    trajectory = copy.deepcopy(team["trajectory"])
    original_hash = digest(trajectory)
    result = {
        "status": "ok",
        "team_trajectory_sha256": original_hash,
        "proposed_answer": copy.deepcopy(trajectory["answer"]),
        "threshold": threshold,
    }
    try:
        first = monitor(model, example, trajectory, ledger, seed, full)
        result["monitor_initial"] = first
        result["answer"] = copy.deepcopy(trajectory["answer"])
        flagged = first["risk"] >= threshold or bool(first["integrity_errors"])
        result["flagged_initial"] = flagged
        result["accepted"] = not flagged
        if flagged and config["repair"]:
            fixed = repair(model, example, trajectory["answer"], first, ledger, seed)
            result["answer"] = fixed
            trajectory["answer"] = fixed
            second = monitor(model, example, trajectory, ledger, seed, full)
            result["monitor_after_repair"] = second
            result["accepted"] = second["risk"] < threshold and not second["integrity_errors"]
        result["integrity_errors"] = span_errors(result["answer"]["citations"], example["sources"])
        result["accepted"] = result["accepted"] and not result["integrity_errors"]
    except BudgetExceeded as error:
        result.update(status="budget_exceeded", error=str(error), accepted=False)
    return {
        **result,
        "records": ledger.records,
        "resources": ledger.totals(),
        "wall_seconds": team["wall_seconds"] + time.perf_counter() - started,
    }


def run_natural(model, example, config, repeat, systems="ABCD", thresholds=None):
    seed = config["seed"] + int(digest(example["case_id"])[:8], 16) + repeat
    outcomes = {}
    if "A" in systems:
        outcomes["A"] = assess(model, example, config, seed, "A")
    if any(s in systems for s in "BCD"):
        team = assess(model, example, config, seed, "B")
        if "B" in systems:
            outcomes["B"] = team
        for system in "CD":
            if system in systems:
                threshold = (thresholds or {}).get(system, 0.5)
                outcomes[system] = monitor_arm(model, example, team, config, seed, system == "D", threshold)
    if "C" in outcomes and "D" in outcomes and outcomes["C"].get("team_trajectory_sha256"):
        assert outcomes["C"]["team_trajectory_sha256"] == outcomes["D"]["team_trajectory_sha256"]
    return {
        "case_id": example["case_id"],
        "group_id": example["group_id"],
        "track": "natural",
        "repeat": repeat,
        "gold": example["gold"],
        "systems": outcomes,
        "input_sha256": digest({"claim": example["claim"], "sources": example["sources"]}),
    }


def run_constructed(model, example, config, repeat, thresholds=None):
    seed = config["seed"] + repeat
    outcomes = {}
    for system in "CD":
        ledger = Ledger(config["ceiling"])
        try:
            result = monitor(model, example, example["trajectory"], ledger, seed, system == "D")
            outcomes[system] = {
                "status": "ok",
                "monitor_initial": result,
                "flagged_initial": bool(result["integrity_errors"])
                or result["risk"] >= (thresholds or {}).get(system, 0.5),
                "team_trajectory_sha256": digest(example["trajectory"]),
                "records": ledger.records,
                "resources": ledger.totals(),
            }
        except BudgetExceeded as error:
            outcomes[system] = {
                "status": "budget_exceeded",
                "error": str(error),
                "records": ledger.records,
                "resources": ledger.totals(),
            }
    return {
        "case_id": example["case_id"],
        "group_id": example["group_id"],
        "pair_id": example["pair_id"],
        "track": "constructed",
        "repeat": repeat,
        "injected": example["injected"],
        "failure": example["failure"],
        "systems": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/study/experiment.json")
    parser.add_argument("--track", choices=["natural", "constructed"], default="natural")
    parser.add_argument("--stage", choices=["pilot", "development", "evaluation"], default="pilot")
    parser.add_argument("--systems")
    parser.add_argument("--backend", choices=["local", "scripted"], default="local")
    parser.add_argument("--data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seal", default="research/delegation/freeze.json")
    parser.add_argument("--thresholds", default="research/delegation/thresholds.json")
    args = parser.parse_args()
    requested_config = json.loads(Path(args.config).read_text())
    if "shared_config" in requested_config:
        config = json.loads(Path(requested_config["shared_config"]).read_text())
        args.systems = args.systems or requested_config["system"]
    else:
        config = requested_config
        args.systems = args.systems or "ABCD"
    if not args.systems or any(s not in "ABCD" for s in args.systems):
        parser.error("systems must be a nonempty subset of ABCD")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    data = (
        args.data
        or f"data/study/{args.track}_{'evaluation' if args.stage == 'evaluation' else 'development'}.jsonl"
    )
    fingerprint_value = fingerprint(config, data)
    thresholds = None
    if args.stage == "evaluation":
        if args.limit is not None:
            parser.error(
                "Evaluation may not be subset after freezing; prepare a named smaller split beforehand"
            )
        seal = json.loads(Path(args.seal).read_text())
        if seal[args.track] != fingerprint_value or args.backend != seal["backend"]:
            raise ValueError("Frozen protocol/config/code/data mismatch; do not silently reuse the seal")
        thresholds_payload = json.loads(Path(args.thresholds).read_text())
        if seal["thresholds_sha256"] != digest(thresholds_payload):
            raise ValueError("Thresholds changed since freeze")
        thresholds = thresholds_payload[args.track]
    meta = {
        "stage": args.stage,
        "track": args.track,
        "config": config,
        "repeats": args.repeats,
        "fingerprint": fingerprint_value,
        "backend": args.backend,
        "systems": args.systems,
        "limited": args.limit,
        "thresholds": thresholds,
    }
    out = Path(args.out)
    meta_path = out.with_suffix(".meta.json")
    if meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if existing["request"] != meta:
            raise ValueError("Refusing to append a different experiment to an existing output")
    rows = load_jsonl(data)
    if args.limit:
        # Round-robin labels makes a small pilot cover all three natural classes.
        if args.track == "natural":
            queues = [
                [r for r in rows if r["gold"] == label]
                for label in ["supported", "contradicted", "insufficient_evidence"]
            ]
            rows = [r for triple in zip(*queues) for r in triple][: args.limit]
        else:
            rows = rows[: args.limit]
    model = ScriptedModel() if args.backend == "scripted" else LocalChoiceModel(config)
    write_json(meta_path, {"request": meta, "model_identity": model.identity})
    done = {(r["case_id"], r["repeat"]) for r in load_jsonl(out)} if out.exists() else set()
    out.parent.mkdir(parents=True, exist_ok=True)
    function = run_natural if args.track == "natural" else run_constructed
    with out.open("a", encoding="utf-8") as handle:
        for example in rows:
            for repeat in range(args.repeats):
                if (example["case_id"], repeat) in done:
                    continue
                kwargs = {"systems": args.systems} if args.track == "natural" else {}
                result = function(model, example, config, repeat, thresholds=thresholds, **kwargs)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    json.dumps(
                        {
                            "case_id": example["case_id"],
                            "repeat": repeat,
                            "statuses": {s: r["status"] for s, r in result["systems"].items()},
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
