"""Strict external schemas; graph state remains JSON serializable."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

LABELS = ["supported", "contradicted", "insufficient_evidence"]
Label = Literal["supported", "contradicted", "insufficient_evidence"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Question(StrictModel):
    claim: str = Field(min_length=1, max_length=4000)
    search_query: str = Field(min_length=1, max_length=2000)
    population: str = ""
    intervention: str = ""
    outcome: str = ""
    # Optional hard constraint; prevents silently using a different paper.
    source_id: str | None = None


class Source(StrictModel):
    source_id: str
    title: str
    url: str
    text: str
    kind: Literal["abstract", "full_text", "synthetic"] = "abstract"


class Span(StrictModel):
    source_id: str
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class Extraction(StrictModel):
    # The proposition is fixed in Question. LLMs may select evidence, not rewrite it.
    passages: list[Span] = Field(max_length=20)


class Prediction(StrictModel):
    label: Label
    probabilities: list[float] = Field(min_length=3, max_length=3)


class Review(StrictModel):
    decision: Literal["approve", "reject"]
    note: str = Field(min_length=1)


class AnswerPlan(StrictModel):
    # Selection is LLM-driven; factual sentences are rendered from validated state.
    evidence_indices: list[int] = Field(max_length=20)


class GraphState(TypedDict, total=False):
    question: str
    parsed: dict
    sources: list[dict]
    passages: list[dict]
    predictions: list[dict]
    validation_errors: list[str]
    review_reasons: list[str]
    review: dict
    answer: str
    status: str
