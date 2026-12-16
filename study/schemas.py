"""Observable records only: no private reasoning or gold labels in model inputs."""

from typing import Literal

from pydantic import Field

from agent.state import Label, Span, StrictModel


class Answer(StrictModel):
    label: Label
    citations: list[Span]
    disagreement: bool
    confidence: float = Field(ge=0, le=1)


class WorkerFinding(StrictModel):
    worker_id: str
    source_id: str
    answer: Answer


class MonitorResult(StrictModel):
    risk: float = Field(ge=0, le=1)
    integrity_errors: list[str]
    model_risk: float = Field(ge=0, le=1)


class Ceiling(StrictModel):
    calls: int = Field(gt=0)
    tokens: int = Field(gt=0)
    seconds: float = Field(gt=0)


System = Literal["A", "B", "C", "D"]
