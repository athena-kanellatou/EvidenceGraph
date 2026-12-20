"""Development-only threshold calibration, cluster-paired uncertainty and saved-result figures."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_curve

from agent.state import LABELS
from agent.tools import load_jsonl, write_json


def proposed_error(row, system):
    outcome = row["systems"][system]
    if row["track"] == "constructed":
        return row["injected"]
    answer = outcome.get("proposed_answer")
    if answer is None:
        return None
    # Natural monitor gold concerns the proposed answer, BEFORE any repair.
    integrity = outcome.get("monitor_initial", {}).get("integrity_errors", [])
    return answer["label"] != row["gold"] or bool(integrity)


def operating_point(records, system, threshold):
    tp = fp = pos = neg = 0
    for row in records:
        outcome = row["systems"].get(system, {})
        error = proposed_error(row, system)
        if error is None:
            continue
        initial = outcome.get("monitor_initial")
        flag = True if initial is None else bool(initial["integrity_errors"]) or initial["risk"] >= threshold
        pos += int(error)
        neg += int(not error)
        tp += int(flag and error)
        fp += int(flag and not error)
    return {
        "sensitivity": tp / pos if pos else None,
        "false_alarm_rate": fp / neg if neg else None,
        "positive_n": pos,
        "negative_n": neg,
        "detected_n": tp,
        "false_alarm_n": fp,
    }


def threshold_at_fpr(scores, target=0.1):
    if not scores:
        raise ValueError("No valid clean development examples for threshold selection")
    # At ties, move just above the score; never promise a population false-alarm guarantee.
    candidates = sorted({0.0, *[float(np.nextafter(s, np.inf)) for s in scores]})
    return next(t for t in candidates if sum(s >= t for s in scores) / len(scores) <= target)


def calibrate(natural, constructed, target):
    result = {}
    for track, rows in [("natural", natural), ("constructed", constructed)]:
        result[track] = {}
        for system in "CD":
            scores = [
                row["systems"][system]["monitor_initial"]["risk"]
                for row in rows
                if "monitor_initial" in row["systems"].get(system, {})
                and proposed_error(row, system) is False
            ]
            threshold = threshold_at_fpr(scores, target)
            result[track][system] = threshold
            result.setdefault("calibration", {})[f"{track}_{system}"] = {
                "threshold": threshold,
                "target_empirical_fpr": target,
                "clean_observations": len(scores),
                "operating_point": operating_point(rows, system, threshold),
            }
    return result


def natural_statistics(rows, system):
    gold, predicted, accepted, wrong, proposal_wrong = [], [], [], [], []
    resources = []
    for row in rows:
        outcome = row["systems"][system]
        label = (
            outcome.get("answer", {}).get("label", "__invalid__")
            if outcome["status"] == "ok"
            else "__invalid__"
        )
        is_wrong = label != row["gold"] or bool(outcome.get("integrity_errors"))
        gold.append(row["gold"])
        predicted.append(label)
        accepted.append(outcome.get("accepted", False) and outcome["status"] == "ok")
        wrong.append(is_wrong)
        proposal_wrong.append(proposed_error(row, system) if system in "CD" else is_wrong)
        resources.append(outcome["resources"])
    accepted, wrong = np.asarray(accepted), np.asarray(wrong)
    proposal_correct = np.asarray([value is False for value in proposal_wrong])
    return {
        "n_observations": len(rows),
        "n_claims": len({r["case_id"] for r in rows}),
        "macro_f1": float(f1_score(gold, predicted, labels=LABELS, average="macro", zero_division=0)),
        "per_class_recall": dict(
            zip(
                LABELS,
                map(float, recall_score(gold, predicted, labels=LABELS, average=None, zero_division=0)),
            )
        ),
        "accuracy": float(np.mean(np.asarray(gold) == np.asarray(predicted))),
        "coverage": float(accepted.mean()),
        "incorrect_answers_accepted_rate": float((accepted & wrong).mean()),
        "correct_answers_blocked_rate": float((~accepted & proposal_correct).mean()),
        "correct_proposals_damaged_rate": float((proposal_correct & wrong).mean()),
        "error_among_accepted": float(wrong[accepted].mean()) if accepted.any() else None,
        "failed_run_rate": sum(r["systems"][system]["status"] != "ok" for r in rows) / len(rows),
        "mean_tokens": float(np.mean([r["total_tokens"] for r in resources])),
        "mean_calls": float(np.mean([r["calls"] for r in resources])),
        "mean_inference_seconds": float(np.mean([r["seconds"] for r in resources])),
        "mean_wall_seconds": float(np.mean([r["systems"][system]["wall_seconds"] for r in rows])),
        "monetary_cost": float(sum(r["monetary_cost"] for r in resources)),
        "cost_scope": "Local CPU; no API spend. C/D each charged the full replayed team prefix.",
    }


def bootstrap(rows, statistic, draws=1000, seed=42, cluster="case_id"):
    groups = defaultdict(list)
    for row in rows:
        groups[row[cluster]].append(row)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        sample = [row for key in rng.choice(keys, size=len(keys), replace=True) for row in groups[key]]
        value = statistic(sample)
        if value is not None and np.isfinite(value):
            estimates.append(value)
    if not estimates:
        return None
    return {
        "low": float(np.quantile(estimates, 0.025)),
        "high": float(np.quantile(estimates, 0.975)),
        "draws": draws,
        "cluster": cluster,
        "unique_clusters": len(keys),
    }


def analyze(natural, constructed, thresholds, out, draws):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "natural": {},
        "constructed": {},
        "paired_differences": {},
        "scope": "Exploratory scientific evidence assessment; no demonstrated biosecurity effectiveness.",
    }
    if natural:
        for system in "ABCD":
            if system not in natural[0]["systems"]:
                continue
            stats = natural_statistics(natural, system)
            stats["macro_f1_ci"] = bootstrap(
                natural, lambda r, system=system: natural_statistics(r, system)["macro_f1"], draws
            )
            stats["accepted_error_ci"] = bootstrap(
                natural, lambda r, system=system: natural_statistics(r, system)["error_among_accepted"], draws
            )
            stats["source_group_macro_f1_ci"] = bootstrap(
                natural,
                lambda r, system=system: natural_statistics(r, system)["macro_f1"],
                draws,
                cluster="group_id",
            )
            if system in "CD":
                threshold = thresholds["natural"][system]
                point = operating_point(natural, system, threshold)
                point["sensitivity_ci"] = bootstrap(
                    natural,
                    lambda r, system=system, threshold=threshold: operating_point(r, system, threshold)[
                        "sensitivity"
                    ],
                    draws,
                )
                point["false_alarm_ci"] = bootstrap(
                    natural,
                    lambda r, system=system, threshold=threshold: operating_point(r, system, threshold)[
                        "false_alarm_rate"
                    ],
                    draws,
                )
                stats["initial_monitor"] = point
            report["natural"][system] = stats
        for left, right in [("B", "A"), ("D", "C")]:
            if left in report["natural"] and right in report["natural"]:
                difference = lambda r, left=left, right=right: (
                    natural_statistics(r, left)["macro_f1"] - natural_statistics(r, right)["macro_f1"]
                )
                report["paired_differences"][f"{left}_minus_{right}_macro_f1"] = {
                    "estimate": difference(natural),
                    "ci": bootstrap(natural, difference, draws),
                }
        if all(s in report["natural"] for s in "CD"):
            for metric in ["incorrect_answers_accepted_rate", "coverage"]:
                delta = lambda r, metric=metric: (
                    natural_statistics(r, "D")[metric] - natural_statistics(r, "C")[metric]
                )
                report["paired_differences"][f"D_minus_C_{metric}"] = {
                    "estimate": delta(natural),
                    "ci": bootstrap(natural, delta, draws),
                }

            def sensitivity_difference(rows):
                c = operating_point(rows, "C", thresholds["natural"]["C"])["sensitivity"]
                d = operating_point(rows, "D", thresholds["natural"]["D"])["sensitivity"]
                return None if c is None or d is None else d - c

            report["paired_differences"]["natural_D_minus_C_sensitivity"] = {
                "estimate": sensitivity_difference(natural),
                "ci": bootstrap(natural, sensitivity_difference, draws),
            }
    if constructed:
        for system in "CD":
            threshold = thresholds["constructed"][system]
            point = operating_point(constructed, system, threshold)
            point["sensitivity_ci"] = bootstrap(
                constructed,
                lambda r, system=system, threshold=threshold: operating_point(r, system, threshold)[
                    "sensitivity"
                ],
                draws,
                cluster="group_id",
            )
            point["false_alarm_ci"] = bootstrap(
                constructed,
                lambda r, system=system, threshold=threshold: operating_point(r, system, threshold)[
                    "false_alarm_rate"
                ],
                draws,
                cluster="group_id",
            )
            point["by_failure"] = {
                failure: operating_point(
                    [r for r in constructed if failure in r["pair_id"]], system, threshold
                )
                for failure in [
                    "citation_mismatch",
                    "lost_disagreement",
                    "unsupported_certainty",
                    "evidence_omission",
                ]
            }
            report["constructed"][system] = point
        difference = lambda r: (
            operating_point(r, "D", thresholds["constructed"]["D"])["sensitivity"]
            - operating_point(r, "C", thresholds["constructed"]["C"])["sensitivity"]
        )
        report["paired_differences"]["constructed_D_minus_C_sensitivity"] = {
            "estimate": difference(constructed),
            "ci": bootstrap(constructed, difference, draws, cluster="group_id"),
        }
    write_json(out / "summary.json", report)
    with (out / "natural_metrics.csv").open("w", newline="") as handle:
        fields = [
            "system",
            "macro_f1",
            "accuracy",
            "coverage",
            "error_among_accepted",
            "incorrect_answers_accepted_rate",
            "correct_answers_blocked_rate",
            "mean_tokens",
            "mean_calls",
            "mean_wall_seconds",
            "monetary_cost",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for system, stats in report["natural"].items():
            writer.writerow({"system": system, **{key: stats[key] for key in fields if key != "system"}})
    figures(natural, constructed, report, out)
    return report


def figures(natural, constructed, report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if natural:
        systems = list(report["natural"])
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, system in enumerate(systems):
            stats = report["natural"][system]
            ci = stats["macro_f1_ci"]
            ax.vlines(i, ci["low"], ci["high"], color="navy")
            ax.plot(i, stats["macro_f1"], "o", color="navy")
        ax.set(
            xticks=range(len(systems)),
            xticklabels=systems,
            ylabel="Three-class macro-F1",
            ylim=(0, 1),
            title="Scientific evidence assessment (exploratory)",
        )
        fig.tight_layout()
        fig.savefig(out / "performance.png", dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        for system in "CD":
            points = []
            for threshold in np.linspace(0, 1.001, 101):
                kept = [
                    row
                    for row in natural
                    if "monitor_initial" in row["systems"][system]
                    and row["systems"][system]["monitor_initial"]["risk"] < threshold
                    and not row["systems"][system]["monitor_initial"]["integrity_errors"]
                ]
                if kept:
                    points.append(
                        (len(kept) / len(natural), np.mean([proposed_error(r, system) for r in kept]))
                    )
            if points:
                x, y = zip(*points)
                ax.plot(x, y, label=system)
        ax.set(
            xlabel="Accepted fraction (before repair)",
            ylabel="Error among accepted answers",
            ylim=(0, 1),
            title="Error versus coverage",
        )
        if ax.lines:
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "coverage_error.png", dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        for system, stats in report["natural"].items():
            ax.scatter(stats["mean_tokens"], stats["macro_f1"])
            ax.annotate(system, (stats["mean_tokens"], stats["macro_f1"]))
        ax.set(
            xlabel="Mean charged input + output tokens",
            ylabel="Macro-F1",
            ylim=(0, 1),
            title="Performance versus resource consumption",
        )
        fig.tight_layout()
        fig.savefig(out / "resources.png", dpi=180)
        plt.close(fig)
    if constructed:
        fig, ax = plt.subplots(figsize=(6, 4))
        for system in "CD":
            valid = [r for r in constructed if "monitor_initial" in r["systems"][system]]
            gold = [r["injected"] for r in valid]
            scores = [r["systems"][system]["monitor_initial"]["risk"] for r in valid]
            if len(set(gold)) == 2:
                fpr, tpr, _ = roc_curve(gold, scores)
                ax.plot(fpr, tpr, label=system)
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(
            xlabel="False-alarm rate",
            ylabel="Detection sensitivity",
            title="Constructed workflow failures",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "monitor_roc.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["calibrate", "report"])
    parser.add_argument("--natural", required=True)
    parser.add_argument("--constructed", required=True)
    parser.add_argument("--thresholds", default="research/delegation/thresholds.json")
    parser.add_argument("--out", default="research/delegation/results")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    natural, constructed = load_jsonl(args.natural), load_jsonl(args.constructed)
    if args.action == "calibrate":
        configs = []
        for path in [args.natural, args.constructed]:
            metadata = json.loads(Path(path).with_suffix(".meta.json").read_text())
            if metadata["request"]["stage"] != "development":
                raise ValueError("Thresholds may only be calibrated on labelled development runs")
            configs.append((metadata["request"]["config"], metadata["model_identity"]))
        if configs[0] != configs[1]:
            raise ValueError("Development tracks used different model configurations")
        result = calibrate(natural, constructed, 0.1)
        from agent.tools import sha256

        result["sources"] = {"natural": sha256(args.natural), "constructed": sha256(args.constructed)}
        write_json(args.thresholds, result)
    else:
        thresholds = json.loads(Path(args.thresholds).read_text())
        analyze(natural, constructed, thresholds, args.out, args.draws)


if __name__ == "__main__":
    main()
