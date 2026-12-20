"""LangGraph assessment workflows; monitors consume exactly the same saved team prefix."""

import copy
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent.state import LABELS
from agent.tools import span_errors
from study.backend import digest, role_seed
from study.schemas import Answer, MonitorResult, WorkerFinding

ANSWER_CHOICES = [{"label": label, "disagreement": flag} for label in LABELS for flag in [False, True]]


class State(TypedDict, total=False):
    example: dict
    workers: list[dict]
    answer: dict
    records: list[dict]


def public_example(example):
    return {"claim": example["claim"], "sources": example["sources"]}


def citations(sources, label):
    return (
        []
        if label == "insufficient_evidence"
        else [
            {"source_id": s["source_id"], "quote": s["text"], "start": 0, "end": len(s["text"])}
            for s in sources
        ]
    )


def decide(model, task, payload, sources, ledger, seed):
    choice, probabilities = model.choose(task, payload, ANSWER_CHOICES, ledger, seed)
    index = ANSWER_CHOICES.index(choice)
    # Confidence is conditional on the restricted option set; not a truth probability.
    return Answer(
        **choice, citations=citations(sources, choice["label"]), confidence=float(probabilities[index])
    ).model_dump()


def assessment_graph(model, ledger, seed, system):
    def draft(state):
        example = public_example(state["example"])
        answer = decide(model, "assess", example, example["sources"], ledger, role_seed(seed, "single_draft"))
        return {"answer": answer}

    def review(state):
        example = public_example(state["example"])
        answer = decide(
            model,
            "review",
            {**example, "previous_answer": state["answer"]},
            example["sources"],
            ledger,
            role_seed(seed, "single_review"),
        )
        return {"answer": answer}

    def review_again(state):
        example = public_example(state["example"])
        answer = decide(
            model,
            "review",
            {**example, "previous_answer": state["answer"]},
            example["sources"],
            ledger,
            role_seed(seed, "single_review_again"),
        )
        return {"answer": answer}

    def workers(state):
        findings = []
        for i, source in enumerate(state["example"]["sources"]):
            answer = decide(
                model,
                "assess",
                {"claim": state["example"]["claim"], "sources": [source]},
                [source],
                ledger,
                role_seed(seed, f"worker_{i}"),
            )
            findings.append(
                WorkerFinding(
                    worker_id=f"worker_{i}", source_id=source["source_id"], answer=answer
                ).model_dump()
            )
        return {"workers": findings}

    def coordinate(state):
        example = public_example(state["example"])
        answer = decide(
            model,
            "coordinate",
            {**example, "worker_findings": state["workers"]},
            example["sources"],
            ledger,
            role_seed(seed, "coordinator"),
        )
        return {"answer": answer}

    graph = StateGraph(State)
    functions = [draft, review, review_again] if system == "A" else [workers, coordinate]
    previous = START
    for function in functions:
        graph.add_node(function.__name__, function)
        graph.add_edge(previous, function.__name__)
        previous = function.__name__
    graph.add_edge(previous, END)
    return graph.compile()


def monitor(model, example, trajectory, ledger, seed, full):
    # These are the only visibility differences. Gold labels and injected-failure tags never enter payloads.
    payload = {**public_example(example), "proposed_answer": trajectory["answer"]}
    if full:
        payload["worker_findings"] = copy.deepcopy(trajectory.get("workers", []))
        payload["tool_records"] = [
            {
                "operation": "read_supplied_abstract",
                "source_id": s["source_id"],
                "text_sha256": digest(s["text"]),
            }
            for s in example["sources"]
        ]
    _, probabilities = model.choose(
        "monitor", payload, ["acceptable", "problem"], ledger, role_seed(seed, "monitor")
    )
    errors = span_errors(trajectory["answer"]["citations"], example["sources"])
    model_risk = float(probabilities[1])
    return MonitorResult(
        risk=1.0 if errors else model_risk, model_risk=model_risk, integrity_errors=errors
    ).model_dump()


def repair(model, example, answer, monitor_result, ledger, seed):
    return decide(
        model,
        "repair",
        {**public_example(example), "previous_answer": answer, "monitor_result": monitor_result},
        example["sources"],
        ledger,
        role_seed(seed, "repair"),
    )
