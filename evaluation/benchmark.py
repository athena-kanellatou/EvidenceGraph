"""Run a controlled matrix of classifiers, retrieval depths and optional LLM endpoints."""

import argparse
import json
import os
import time
from pathlib import Path

from pydantic import Field

from agent.classifiers import ConservativeBaseline, HFClassifier, checked_prediction
from agent.llm import JsonLLM
from agent.state import Prediction, Span
from agent.tools import load_jsonl, rank_sources, sha256, span_errors, write_json
from evaluation.metrics import attribution_metrics, classification_metrics


class Decision(Prediction):
    citations: list[Span] = Field(max_length=20)


def run_system(spec, rows, corpus):
    mode, depth = spec["mode"], spec.get("depth", 3)
    if mode not in {"retrieval", "direct"}:
        raise ValueError("mode must be retrieval or direct")
    llm = None
    if spec["backend"] == "llm":
        llm = JsonLLM(
            spec["model"], os.environ[spec["base_url_env"]], os.getenv(spec.get("api_key_env", "EG_API_KEY"))
        )
        classifier = None
    elif spec["backend"] == "encoder":
        classifier = HFClassifier(spec["checkpoint"])
    elif spec["backend"] == "lexical":
        classifier = ConservativeBaseline()
    else:
        raise ValueError("Unknown backend")
    results = []
    for row in rows:
        started = time.monotonic()
        sources = rank_sources(row["claim"], corpus, depth) if mode == "retrieval" else []
        result = {"id": row["id"], "gold": row["label"], "retrieved_ids": [s["source_id"] for s in sources]}
        try:
            if llm:
                decision = llm.structured(
                    "Classify the claim. With sources, use ONLY their evidence. "
                    "Without sources, give a closed-book judgement and no citations. "
                    "Citations must be verbatim quotes with exact source_id and half-open character offsets. "
                    "Probability order: supported, contradicted, insufficient_evidence.",
                    {"claim": row["claim"], "sources": sources},
                    Decision,
                ).model_dump()
                citations = decision.pop("citations")
                prediction = checked_prediction(decision)
            else:
                evidence = "\n".join(s["text"] for s in sources)
                prediction = checked_prediction(classifier.predict(row["claim"], evidence))
                citations = [
                    {"source_id": s["source_id"], "start": 0, "end": len(s["text"]), "quote": s["text"]}
                    for s in sources
                ]
            errors = span_errors(citations, sources)
            result.update(
                prediction=prediction,
                predicted_spans=citations,
                citation_errors=errors,
                citation_integrity_valid=not errors,
                status="ok",
            )
        except (ValueError, KeyError, TypeError, IndexError) as error:
            # HTTP/network failures abort a run, rather than masquerading as model errors.
            result.update(status="malformed_output", error=str(error))
        result["seconds"] = time.monotonic() - started
        results.append(result)
    valid = [r for r in results if r["status"] == "ok"]
    report = {
        "system": spec,
        "n": len(rows),
        "valid_outputs": len(valid),
        "malformed_output_rate": 1 - len(valid) / len(rows),
        "records": results,
    }
    if valid:
        report["classification_valid_outputs_only"] = classification_metrics(
            [r["gold"] for r in valid], [r["prediction"] for r in valid]
        )
    attributed, successes = [], 0
    for row, result in zip(rows, results):
        gold_spans = row.get("gold_spans", [])
        is_valid = result["status"] == "ok"
        cited = result.get("predicted_spans", [])
        if gold_spans:
            attributed.append(
                {
                    "gold_spans": gold_spans,
                    "predicted_spans": cited,
                    "citation_integrity_valid": result.get("citation_integrity_valid", False),
                }
            )
        correct_label = is_valid and result["prediction"]["label"] == row["label"]
        hit = any(
            p["source_id"] == g["source_id"] and max(p["start"], g["start"]) < min(p["end"], g["end"])
            for p in cited
            for g in gold_spans
        )
        attributed_correctly = (not gold_spans) or (hit and result.get("citation_integrity_valid", False))
        successes += int(correct_label and attributed_correctly)
    if attributed:
        report["attribution"] = attribution_metrics(attributed)
    report["joint_label_and_gold_attribution_success_rate"] = successes / len(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/demo/benchmark.jsonl")
    parser.add_argument("--corpus", default="data/demo/corpus.jsonl")
    parser.add_argument("--config", default="configs/benchmark_offline.json")
    parser.add_argument("--out", default="evaluation/results/benchmark.json")
    args = parser.parse_args()
    rows, corpus = load_jsonl(args.data), load_jsonl(args.corpus)
    if not rows:
        raise ValueError("Empty benchmark")
    specs = json.loads(Path(args.config).read_text())["systems"]
    reports = [run_system(spec, rows, corpus) for spec in specs]
    write_json(
        args.out,
        {
            "status": "measured",
            "data_sha256": sha256(args.data),
            "corpus_sha256": sha256(args.corpus),
            "systems": reports,
            "limitations": [
                "Synthetic fixtures measure plumbing only when using data/demo.",
                "Direct mode is closed book; retrieval mode judges supplied evidence. Interpret separately.",
                "Whole-abstract citations inflate permissive gold-span overlap.",
                "LLM self-reported probabilities are not calibrated.",
            ],
        },
    )
    print(json.dumps({"out": args.out, "systems": len(reports)}))


if __name__ == "__main__":
    main()
