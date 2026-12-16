"""Fixed LangGraph topology with checkpointed conditional human review."""

from itertools import pairwise

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import Nodes
from agent.state import GraphState


def build_graph(retriever, classifier, *, llm=None, checkpointer=None, **options):
    nodes = Nodes(retriever, classifier, llm=llm, **options)
    workflow = StateGraph(GraphState)
    sequence = [
        "parse_question",
        "retrieve_sources",
        "extract_claims",
        "classify_evidence",
        "validate_citations",
    ]
    for name in sequence + ["human_review", "compose_answer"]:
        workflow.add_node(name, getattr(nodes, name))
    workflow.add_edge(START, sequence[0])
    for left, right in pairwise(sequence):
        workflow.add_edge(left, right)
    workflow.add_conditional_edges(
        "validate_citations",
        nodes.route,
        {"human_review": "human_review", "compose_answer": "compose_answer"},
    )
    workflow.add_edge("human_review", "compose_answer")
    workflow.add_edge("compose_answer", END)
    return workflow.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
