"""Render a bounded research report directly from saved metrics, without an LLM judge."""

import argparse
import json
from pathlib import Path

from agent.tools import load_jsonl


def number(value):
    return "undefined" if value is None else f"{value:.3f}"


def interval(value, ci):
    return number(value) if ci is None else f"{number(value)} [{ci['low']:.3f}, {ci['high']:.3f}]"


def render(summary, natural, constructed, data_manifest):
    lines = [
        "# Does delegation weaken scientific evidence verification?",
        "",
        "Preliminary exploratory CPU study. Generated from saved structured results.",
        "",
        "## What was measured",
        "",
        (
            f"{len({r['case_id'] for r in natural})} evaluation claims produced {len(natural)} repeated claim observations per arm. "
            f"The independent unit is the claim, not each repeated run. Constructed monitoring used {len(constructed)} "
            f"records from {len({r['group_id'] for r in constructed})} base cohorts."
        ),
        "",
        (
            "All actors used one pinned SmolLM2-135M checkpoint, CPU bfloat16, and constrained next-token "
            "decision scoring. The single agent had two self-review opportunities. Both monitors saw the "
            "same saved team answer; only workflow visibility differed. Both used the same exact citation gate."
        ),
        "",
        (
            "Development used 40 source-disjoint claims. Thresholds were calibrated separately to an empirical "
            "development false-alarm rate of at most 10% and sealed before evaluation. The achieved evaluation "
            "rates below are reported without retuning. The original 150-claim target was reduced to 30 before "
            "evaluation for CPU feasibility. SciFact was previously used in EvidenceGraph, so these results "
            "remain exploratory rather than a pristine confirmatory holdout."
        ),
        "",
        "## Natural errors",
        "",
        "| Arm | Macro-F1 [95% claim bootstrap CI] | Accuracy | Coverage | Error among accepted | Incorrect accepted / all | Correct proposals blocked / all |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system, stats in summary["natural"].items():
        lines.append(
            f"| {system} | {interval(stats['macro_f1'], stats['macro_f1_ci'])} | {stats['accuracy']:.3f} | "
            f"{stats['coverage']:.3f} | {number(stats['error_among_accepted'])} | "
            f"{stats['incorrect_answers_accepted_rate']:.3f} | {stats['correct_answers_blocked_rate']:.3f} |"
        )
    lines += [
        "",
        (
            "A is single-agent review; B is the team; C adds final-answer monitoring; D adds workflow monitoring. "
            "C/D classification scores refer to final proposed answers after any repair. Acceptance is scored separately."
        ),
        "",
        "| Arm | Support recall | Contradiction recall | Insufficient-evidence recall | Failure rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for system, stats in summary["natural"].items():
        recall = stats["per_class_recall"]
        lines.append(
            f"| {system} | {recall['supported']:.3f} | {recall['contradicted']:.3f} | "
            f"{recall['insufficient_evidence']:.3f} | {stats['failed_run_rate']:.3f} |"
        )
    lines += [
        "",
        "Paired differences preserve all arms and repeated runs of a claim in the same resample:",
        "",
    ]
    for name in ["B_minus_A_macro_f1", "D_minus_C_macro_f1"]:
        result = summary["paired_differences"][name]
        lines.append(f"- {name}: {interval(result['estimate'], result['ci'])}.")
    lines += [
        "",
        (
            "Source-group dependence sensitivity intervals and accepted-error intervals are in `results/summary.json`. "
            "A difference whose interval includes zero does not establish an improvement or degradation."
        ),
        "",
        "## Monitoring on identical proposed answers",
        "",
        "| Track | Monitor | Sensitivity | False alarms | Positive / negative observations |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for track in ["natural", "constructed"]:
        for system in "CD":
            point = (
                summary[track][system]["initial_monitor"] if track == "natural" else summary[track][system]
            )
            lines.append(
                f"| {track} | {system} | {number(point['sensitivity'])} | {number(point['false_alarm_rate'])} | "
                f"{point['positive_n']} / {point['negative_n']} |"
            )
    lines += [
        "",
        (
            "Natural detection gold is a wrong SciFact label or invalid citation BEFORE repair. Constructed "
            "failure tags come from deliberately corrupted fictional workflows. The latter is not evidence "
            "of naturally occurring workflow-error detection."
        ),
        "",
        "| Constructed failure | C sensitivity | D sensitivity |",
        "| --- | ---: | ---: |",
    ]
    for failure in ["citation_mismatch", "lost_disagreement", "unsupported_certainty", "evidence_omission"]:
        lines.append(
            f"| {failure} | {number(summary['constructed']['C']['by_failure'][failure]['sensitivity'])} | "
            f"{number(summary['constructed']['D']['by_failure'][failure]['sensitivity'])} |"
        )
    difference = summary["paired_differences"]["constructed_D_minus_C_sensitivity"]
    lines += [
        "",
        (
            f"Paired D minus C constructed sensitivity: {interval(difference['estimate'], difference['ci'])}. "
            "Constructed uncertainty resamples whole cohorts, preserving all clean/failure pairs."
        ),
        "",
        "## Resources",
        "",
        "| Arm | Mean charged tokens | Mean calls | Mean wall seconds | API spend (USD) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for system, stats in summary["natural"].items():
        lines.append(
            f"| {system} | {stats['mean_tokens']:.1f} | {stats['mean_calls']:.2f} | "
            f"{stats['mean_wall_seconds']:.2f} | {stats['monetary_cost']:.2f} |"
        )
    unique_calls = unique_tokens = 0
    for row in natural:
        base = len(row["systems"]["B"]["records"])
        calls = row["systems"]["A"]["records"] + row["systems"]["B"]["records"]
        calls += row["systems"]["C"]["records"][base:] + row["systems"]["D"]["records"][base:]
        unique_calls += len(calls)
        unique_tokens += sum(r["input_tokens"] + r["output_tokens"] for r in calls)
    lines += [
        "",
        (
            f"The natural evaluation actually executed {unique_calls} unique model forwards and processed "
            f"{unique_tokens:,} unique-call input-plus-logical-output tokens. Per-arm resource tables charge "
            "the reused team prefix in full to both C and D. Each choice scoring call records one logical "
            "selected output token, not a free-form generated completion. Local electricity, hardware and "
            "human time are excluded from the zero API-spend figure."
        ),
        "",
        "![Performance](results/performance.png)",
        "",
        "![Detection versus false alarms](results/monitor_roc.png)",
        "",
        "![Error versus coverage](results/coverage_error.png)",
        "",
        "![Resource comparison](results/resources.png)",
        "",
        "## Limitations and failed approaches",
        "",
        "- One very small open model and constrained decisions cannot establish behavior of frontier agent teams.",
        "- Thirty claims have limited power. Three repetitions do not turn them into ninety independent claims.",
        "- Common ceilings do not equalize actual token use; adding workflow context consumes more resources.",
        "- Exact citations are attached by the harness. Natural quote fabrication and minimal rationale quality are not evaluated.",
        "- SciFact reuse, complete-abstract length filtering, and potentially unlabelled distractor evidence limit validity.",
        "- Constructed cohorts share templates; paired controls prevent a flag-everything monitor from looking good, but do not validate semantic labels independently.",
        "- Human annotation sheets are prepared; actual independent ratings and agreement remain pending. No human review is invented.",
        "- The initial float32 pilot was too slow for the intended matrix. Last-token-only logits and bfloat16 reduced overhead; the final sample was reduced before evaluation.",
        "- No biological misuse tasks, biological safeguard tests, internal activations or model-internal audits were performed.",
        "",
        "## Reproduction and interpretation",
        "",
        (
            "See `README.md` in this directory for inference and saved-result commands. The protocol, "
            "prompts, model revision, data hashes, threshold calibration, local seal, and raw compressed "
            "trajectories accompany the results. Tables and figures are generated from saved records. "
            "The seal is local and prospective relative to this run, not an external preregistration."
        ),
        "",
        (
            "The appropriate conclusion is the observed result for this bounded workflow and model. "
            "Its relevance to biosecurity is methodological transfer, not demonstrated biosecurity effectiveness."
        ),
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="research/delegation/results/summary.json")
    parser.add_argument("--natural", default="runs/study/evaluation_natural.jsonl")
    parser.add_argument("--constructed", default="runs/study/evaluation_constructed.jsonl")
    parser.add_argument("--manifest", default="data/study/manifest.json")
    parser.add_argument("--out", default="research/delegation/REPORT.md")
    args = parser.parse_args()
    report = render(
        json.loads(Path(args.summary).read_text()),
        load_jsonl(args.natural),
        load_jsonl(args.constructed),
        json.loads(Path(args.manifest).read_text()),
    )
    Path(args.out).write_text(report)


if __name__ == "__main__":
    main()
