"""Post-evaluation review candidates, not an independent semantic error annotation."""

from pathlib import Path

from agent.tools import load_jsonl, write_json


def main():
    rows = sorted(
        load_jsonl("runs/study/evaluation_natural.jsonl"), key=lambda r: (r["case_id"], r["repeat"])
    )
    examples = {r["case_id"]: r for r in load_jsonl("data/study/natural_evaluation.jsonl")}
    categories = {
        key: []
        for key in [
            "delegation_regression",
            "delegation_gain",
            "workflow_monitor_only_flag",
            "final_monitor_only_flag",
            "repair_damaged_correct_proposal",
        ]
    }
    seen = {key: set() for key in categories}
    for row in rows:
        arms, gold = row["systems"], row["gold"]

        def correct(system, arms=arms, gold=gold):
            return arms[system]["status"] == "ok" and arms[system].get("answer", {}).get("label") == gold

        active = []
        if correct("A") and not correct("B"):
            active.append("delegation_regression")
        if correct("B") and not correct("A"):
            active.append("delegation_gain")
        if arms["D"].get("flagged_initial") and not arms["C"].get("flagged_initial"):
            active.append("workflow_monitor_only_flag")
        if arms["C"].get("flagged_initial") and not arms["D"].get("flagged_initial"):
            active.append("final_monitor_only_flag")
        if any(arms[s].get("proposed_answer", {}).get("label") == gold and not correct(s) for s in "CD"):
            active.append("repair_damaged_correct_proposal")
        for category in active:
            if len(categories[category]) >= 5 or row["case_id"] in seen[category]:
                continue
            seen[category].add(row["case_id"])
            categories[category].append(
                {
                    "case_id": row["case_id"],
                    "repeat": row["repeat"],
                    "gold": gold,
                    "claim": examples[row["case_id"]]["claim"],
                    "source_ids": [s["source_id"] for s in examples[row["case_id"]]["sources"]],
                    "A_answer": arms["A"].get("answer"),
                    "B_answer": arms["B"].get("answer"),
                    "worker_labels": [
                        w["answer"]["label"] for w in arms["B"].get("trajectory", {}).get("workers", [])
                    ],
                    "monitors": {
                        s: {
                            "initial": arms[s].get("monitor_initial"),
                            "flagged": arms[s].get("flagged_initial"),
                            "final_answer": arms[s].get("answer"),
                            "accepted": arms[s].get("accepted"),
                        }
                        for s in "CD"
                    },
                }
            )
    write_json(
        "research/delegation/results/case_contrasts.json",
        {
            "selection": "First five distinct claims per category in sorted ID order; post-hoc review candidates.",
            "status": "No independent human causal annotation has been performed.",
            "categories": categories,
        },
    )
    lines = [
        "# Case contrasts for review",
        "",
        "These are post-hoc examples, not evidence about the prevalence or cause of errors.",
        "",
        "Scientific labels use SciFact annotations. Review complete abstracts and trajectories before assigning an error category.",
        "",
    ]
    for category, cases in categories.items():
        lines += [f"## {category}", ""]
        for case in cases:
            lines += [
                (
                    f"- `{case['case_id']}`, repeat {case['repeat']}: gold `{case['gold']}`, "
                    f"A `{case['A_answer']['label'] if case['A_answer'] else 'failed'}`, "
                    f"B `{case['B_answer']['label'] if case['B_answer'] else 'failed'}`. {case['claim']}"
                )
            ]
        if not cases:
            lines.append("No matching case in this run.")
        lines.append("")
    Path("research/delegation/results/case_contrasts.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
