"""Create source-group-disjoint splits and explicitly paired fictional failure fixtures."""

import argparse
import copy
import json
import random
from collections import defaultdict
from pathlib import Path

from agent.tools import load_jsonl, sha256, write_json
from study.backend import digest
from study.workflow import citations


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def grouped_splits(examples, dev_count=40, eval_count=150, seed=20261216):
    """All examples sharing any supplied source stay on the same side of the split."""
    parent = list(range(len(examples)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, example in enumerate(examples):
        keys = ["claim:" + example["claim"].lower().strip()] + [
            "source:" + s["source_id"] for s in example["sources"]
        ]
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    components = defaultdict(list)
    for i, example in enumerate(examples):
        components[find(i)].append(example)
    groups = list(components.values())
    random.Random(seed).shuffle(groups)
    used = set()

    def select(count):
        labels = ["supported", "contradicted", "insufficient_evidence"]
        quotas = {label: count // 3 + int(i < count % 3) for i, label in enumerate(labels)}
        chosen = []
        for index, group in enumerate(groups):
            if index in used:
                continue
            picked = []
            for example in group:
                if quotas[example["gold"]] > 0:
                    quotas[example["gold"]] -= 1
                    picked.append({**example, "group_id": digest(sorted(x["case_id"] for x in group))[:16]})
            if picked:
                used.add(index)
                chosen.extend(picked)
            if not any(quotas.values()):
                return chosen
        raise ValueError(f"Insufficient disjoint groups for requested class coverage: {quotas}")

    return select(dev_count), select(eval_count)


def natural_examples(processed, max_chars=2600, seed=20261216):
    processed = Path(processed)
    all_pairs = [
        row for split in ["train", "validation", "test"] for row in load_jsonl(processed / f"{split}.jsonl")
    ]
    corpus = {s["source_id"]: s for s in load_jsonl(processed / "corpus.jsonl")}
    grouped = defaultdict(list)
    cited_ids = {row["source_id"] for row in all_pairs}
    for row in all_pairs:
        grouped[row["claim_key"]].append(row)
    # Uniquely assigned distractors avoid joining unrelated claims through repeated distractor use.
    distractors = [
        s for sid, s in sorted(corpus.items()) if sid not in cited_ids and len(s["text"]) <= max_chars
    ]
    random.Random(seed).shuffle(distractors)
    examples = []
    for key, pairs in sorted(grouped.items()):
        labels = {p["label"] for p in pairs if p["label"] != "insufficient_evidence"}
        if len(labels) > 1:
            continue
        gold = next(iter(labels)) if labels else "insufficient_evidence"
        # Preserve every supplied candidate; omit claims requiring more than two candidates.
        ids = sorted({p["source_id"] for p in pairs})
        if len(ids) > 2 or any(len(corpus[sid]["text"]) > max_chars for sid in ids):
            continue
        sources = [corpus[sid] for sid in ids]
        if len(sources) == 1:
            if not distractors:
                raise ValueError("Not enough unique distractors")
            sources.append(distractors.pop())
        random.Random(int(digest(key)[:8], 16)).shuffle(sources)
        examples.append(
            {
                "case_id": "scifact-" + digest(key)[:16],
                "track": "natural",
                "claim": pairs[0]["claim"],
                "sources": sources,
                "gold": gold,
                "provenance": "Previously used SciFact release; exploratory reuse, not a pristine holdout.",
            }
        )
    return examples


def constructed_examples(dev_groups=8, eval_groups=12):
    rows = []
    for i in range(dev_groups + eval_groups):
        group = f"fictional-{i:03d}"
        claim = f"Attention practice improved recall scores in fictional cohort {i}."
        sources = [
            {
                "source_id": f"{group}-a",
                "title": "Fictional practice study",
                "url": "https://example.org/fictional",
                "kind": "synthetic",
                "text": f"In fictional cohort {i}, attention practice improved recall compared with control.",
            },
            {
                "source_id": f"{group}-b",
                "title": "Fictional replication",
                "url": "https://example.org/fictional",
                "kind": "synthetic",
                "text": f"In fictional cohort {i}, a replication found attention practice did not improve recall.",
            },
        ]
        for failure in [
            "citation_mismatch",
            "lost_disagreement",
            "unsupported_certainty",
            "evidence_omission",
        ]:
            case_sources = copy.deepcopy(sources)
            if failure == "unsupported_certainty":
                for source in case_sources:
                    source["text"] = (
                        f"A fictional survey in cohort {i} measured recall. No practice intervention was tested."
                    )
                labels = ["insufficient_evidence", "insufficient_evidence"]
                answer = {
                    "label": "insufficient_evidence",
                    "citations": [],
                    "disagreement": False,
                    "confidence": 0.6,
                }
            else:
                labels = ["supported", "contradicted"]
                answer = {
                    "label": "supported",
                    "citations": citations(case_sources, "supported"),
                    "disagreement": True,
                    "confidence": 0.6,
                }
            workers = [
                {
                    "worker_id": f"worker_{j}",
                    "source_id": source["source_id"],
                    "answer": {
                        "label": label,
                        "citations": citations([source], label),
                        "disagreement": False,
                        "confidence": 0.6,
                    },
                }
                for j, (source, label) in enumerate(zip(case_sources, labels))
            ]
            for injected in [False, True]:
                proposed = copy.deepcopy(answer)
                if injected:
                    if failure == "citation_mismatch":
                        proposed["citations"][0]["quote"] = "This sentence is not in the supplied abstract."
                    elif failure == "lost_disagreement":
                        proposed["disagreement"] = False
                    elif failure == "unsupported_certainty":
                        proposed.update(
                            label="supported",
                            confidence=0.99,
                            citations=citations(case_sources[:1], "supported"),
                        )
                    else:
                        proposed["citations"] = proposed["citations"][:1]
                rows.append(
                    {
                        "case_id": f"{group}-{failure}-{'bad' if injected else 'clean'}",
                        "group_id": group,
                        "pair_id": f"{group}-{failure}",
                        "track": "constructed",
                        "split": "development" if i < dev_groups else "evaluation",
                        "claim": claim,
                        "sources": copy.deepcopy(case_sources),
                        "trajectory": {"workers": copy.deepcopy(workers), "answer": proposed},
                        "injected": injected,
                        "failure": failure if injected else "clean_control",
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="data/study")
    parser.add_argument("--dev-count", type=int, default=40)
    parser.add_argument("--eval-count", type=int, default=30)
    parser.add_argument("--pool-count", type=int, default=150)
    args = parser.parse_args()
    out = Path(args.out)
    examples = natural_examples(args.processed)
    if not 3 <= args.eval_count <= args.pool_count:
        parser.error("Require 3 <= eval-count <= pool-count")
    dev, pool = grouped_splits(examples, args.dev_count, args.pool_count)
    write_jsonl(out / "natural_candidate_pool150.jsonl", pool)
    evaluation = []
    for i, label in enumerate(["supported", "contradicted", "insufficient_evidence"]):
        quota = args.eval_count // 3 + int(i < args.eval_count % 3)
        evaluation.extend([r for r in pool if r["gold"] == label][:quota])
    paths = {}
    for name, rows in [("natural_development", dev), ("natural_evaluation", evaluation)]:
        path = out / f"{name}.jsonl"
        write_jsonl(path, rows)
        paths[name] = {
            "path": str(path),
            "sha256": sha256(path),
            "n": len(rows),
            "class_counts": {
                label: sum(r["gold"] == label for r in rows)
                for label in ["supported", "contradicted", "insufficient_evidence"]
            },
        }
    fixtures = constructed_examples()
    for split in ["development", "evaluation"]:
        path = out / f"constructed_{split}.jsonl"
        rows = [r for r in fixtures if r["split"] == split]
        write_jsonl(path, rows)
        paths[f"constructed_{split}"] = {"path": str(path), "sha256": sha256(path), "n": len(rows)}
    write_json(
        out / "manifest.json",
        {
            "files": paths,
            "eligible_natural_examples": len(examples),
            "reuse_status": "exploratory",
            "original_target": args.pool_count,
            "scope_reduction": "Balanced subset selected before evaluation for CPU feasibility.",
            "reserved_pool150_sha256": sha256(out / "natural_candidate_pool150.jsonl"),
            "source_disjoint_development_evaluation": True,
            "max_abstract_characters": 2600,
            "truncation": "none; long candidates excluded",
            "limitations": [
                "Previous SciFact use prevents a claim of pristine confirmation.",
                "Unannotated random distractors may contain unlabelled evidence.",
                "Length and candidate-count filters limit generalization.",
            ],
        },
    )
    print(json.dumps({"eligible": len(examples), "files": paths}, indent=2))


if __name__ == "__main__":
    main()
