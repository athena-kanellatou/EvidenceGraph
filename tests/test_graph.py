import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent.graph import build_graph
from agent.nodes import Nodes
from agent.state import AnswerPlan, Extraction, Question

SOURCE = {
    "source_id": "paper1",
    "title": "Study",
    "url": "https://example.org/study",
    "text": "Training improved attention.",
    "kind": "synthetic",
}


class FixedClassifier:
    def __init__(self, label="supported", probabilities=None):
        self.label = label
        self.probabilities = probabilities or [0.95, 0.02, 0.03]

    def predict(self, claim, evidence):
        return {"label": self.label, "probabilities": self.probabilities}


def retrieve(query, k, source_id=None):
    return [SOURCE] if source_id is None or source_id == "paper1" else []


def test_high_confidence_answer_has_exact_source():
    graph = build_graph(retrieve, FixedClassifier())
    result = graph.invoke(
        {"question": "Training improves attention."}, {"configurable": {"thread_id": "high"}}
    )
    assert result["status"] == "complete"
    assert "paper1" in result["answer"]
    assert SOURCE["text"] in result["answer"]
    assert not result["validation_errors"]


def test_review_survives_new_graph_and_database_connection(tmp_path):
    path = str(tmp_path / "checkpoints.sqlite")
    config = {"configurable": {"thread_id": "durable"}}
    with SqliteSaver.from_conn_string(path) as saver:
        graph = build_graph(retrieve, FixedClassifier(probabilities=[0.6, 0.2, 0.2]), checkpointer=saver)
        result = graph.invoke({"question": "Training improves attention."}, config)
        assert "__interrupt__" in result
        assert "answer" not in result
    with SqliteSaver.from_conn_string(path) as saver:
        graph = build_graph(retrieve, FixedClassifier(), checkpointer=saver)
        result = graph.invoke(
            Command(resume={"decision": "approve", "note": "Examined the passage."}), config
        )
        assert result["status"] == "complete"
        assert result["predictions"][0]["probabilities"] == [0.6, 0.2, 0.2]


@pytest.mark.parametrize("decision,status", [("approve", "abstained"), ("reject", "rejected")])
def test_no_sources_never_produces_supported_answer(decision, status):
    graph = build_graph(lambda *args: [], FixedClassifier())
    config = {"configurable": {"thread_id": "empty"}}
    result = graph.invoke({"question": "Unknown intervention helps."}, config)
    assert "__interrupt__" in result
    result = graph.invoke(Command(resume={"decision": decision, "note": "No evidence available."}), config)
    assert result["status"] == status


class FabricatingLLM:
    def structured(self, instruction, payload, schema):
        if schema is Question:
            return Question(claim="Training helps.", search_query="Training")
        if schema is Extraction:
            return Extraction(
                passages=[{"source_id": "paper1", "quote": "Invented evidence.", "start": 0, "end": 18}]
            )
        raise AssertionError("Composition must not run with an invalid quote")


def test_human_approval_cannot_override_invalid_span():
    graph = build_graph(retrieve, FixedClassifier(), llm=FabricatingLLM())
    config = {"configurable": {"thread_id": "forged"}}
    first = graph.invoke({"question": "Training helps?"}, config)
    assert first["validation_errors"]
    result = graph.invoke(Command(resume={"decision": "approve", "note": "Approved."}), config)
    assert result["status"] == "blocked"
    assert "Invented evidence" not in result["answer"]


def test_conflicting_predictions_require_review():
    nodes = Nodes(retrieve, FixedClassifier())
    state = {
        "passages": [
            {"source_id": "paper1", "quote": SOURCE["text"], "start": 0, "end": len(SOURCE["text"])}
        ],
        "sources": [SOURCE],
        "predictions": [
            {"label": "supported", "probabilities": [0.95, 0.02, 0.03]},
            {"label": "contradicted", "probabilities": [0.02, 0.95, 0.03]},
        ],
    }
    result = nodes.validate_citations(state)
    assert "conflicting evidence" in result["review_reasons"]


def test_explicit_paper_constraint_is_hard_filter():
    graph = build_graph(retrieve, FixedClassifier(), source_id="different_paper")
    result = graph.invoke({"question": "Training helps."}, {"configurable": {"thread_id": "paper"}})
    assert not result["sources"]
    assert "__interrupt__" in result


def test_composer_rejects_dropped_evidence():
    class DroppingLLM:
        def structured(self, instruction, payload, schema):
            assert schema is AnswerPlan
            return AnswerPlan(evidence_indices=[])

    nodes = Nodes(retrieve, FixedClassifier(), llm=DroppingLLM())
    state = {
        "parsed": {"claim": "Training helps."},
        "validation_errors": [],
        "sources": [SOURCE],
        "passages": [
            {"source_id": "paper1", "quote": SOURCE["text"], "start": 0, "end": len(SOURCE["text"])}
        ],
        "predictions": [FixedClassifier().predict("", "")],
    }
    with pytest.raises(ValueError, match="dropped"):
        nodes.compose_answer(state)


def test_valid_structured_llm_path_connects_parse_extract_and_compose():
    class ValidLLM:
        def structured(self, instruction, payload, schema):
            if schema is Question:
                return Question(claim="Training improves attention.", search_query="attention")
            if schema is Extraction:
                return Extraction(
                    passages=[
                        {
                            "source_id": "paper1",
                            "quote": SOURCE["text"],
                            "start": 0,
                            "end": len(SOURCE["text"]),
                        }
                    ]
                )
            if schema is AnswerPlan:
                return AnswerPlan(evidence_indices=[0])
            raise AssertionError("Unexpected schema")

    graph = build_graph(retrieve, FixedClassifier(), llm=ValidLLM())
    result = graph.invoke(
        {"question": "Does training help attention?"}, {"configurable": {"thread_id": "structured"}}
    )
    assert result["status"] == "complete"
    assert "supported" in result["answer"]
