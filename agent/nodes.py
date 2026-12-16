"""Graph nodes: dependencies injected for deterministic testing and provider swaps."""

import re

from langgraph.types import interrupt

from agent.classifiers import checked_prediction
from agent.state import AnswerPlan, Extraction, Question, Review
from agent.tools import span_errors


class Nodes:
    def __init__(self, retriever, classifier, llm=None, k=3, threshold=0.8, source_id=None, extractor=None):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.retriever, self.classifier, self.llm = retriever, classifier, llm
        self.k, self.threshold, self.source_id = k, threshold, source_id
        self.extractor = extractor

    def parse_question(self, state):
        if self.llm:
            parsed = self.llm.structured(
                "Convert the question to one atomic testable proposition. "
                "Keep any explicit paper identity. Do not supply an answer.",
                {"question": state["question"]},
                Question,
            )
        else:
            # Offline input must itself be a proposition. No fake LLM parsing.
            parsed = Question(claim=state["question"], search_query=state["question"])
        if self.source_id:
            parsed.source_id = self.source_id
        return {"parsed": parsed.model_dump(), "status": "running"}

    def retrieve_sources(self, state):
        q = state["parsed"]
        return {"sources": self.retriever(q["search_query"], self.k, q["source_id"])}

    def extract_claims(self, state):
        if self.extractor:
            extraction = self.extractor(state["parsed"]["claim"], state["sources"])
            passages = [p.model_dump() for p in extraction.passages]
        elif self.llm:
            extraction = self.llm.structured(
                "Select passages relevant to the fixed claim, including "
                "contradictory passages. Copy verbatim quotes and exact 0-based half-open character offsets "
                "in source.text. Return an empty list if no relevant passage exists.",
                {"claim": state["parsed"]["claim"], "sources": state["sources"]},
                Extraction,
            )
            passages = [p.model_dump() for p in extraction.passages]
        else:
            # Use full abstract: training uses claim + full abstract too.
            passages = [
                {"source_id": s["source_id"], "quote": s["text"], "start": 0, "end": len(s["text"])}
                for s in state["sources"]
                if s["text"]
            ]
        return {"passages": passages}

    def classify_evidence(self, state):
        predictions = [
            checked_prediction(self.classifier.predict(state["parsed"]["claim"], p["quote"]))
            for p in state["passages"]
        ]
        return {"predictions": predictions}

    def validate_citations(self, state):
        errors = span_errors(state["passages"], state["sources"])
        if len(state["passages"]) != len(state["predictions"]):
            errors.append("prediction count does not match passage count")
        reasons = list(errors)
        if getattr(self.classifier, "requires_review", False):
            reasons.append("experimental classifier requires review")
        if not state["passages"]:
            reasons.append("no relevant evidence retrieved")
        for pred in state["predictions"]:
            if max(pred["probabilities"]) < self.threshold:
                reasons.append("low confidence")
            if pred["label"] == "insufficient_evidence":
                reasons.append("insufficient evidence")
        labels = {p["label"] for p in state["predictions"]}
        if "supported" in labels and "contradicted" in labels:
            reasons.append("conflicting evidence")
        return {"validation_errors": errors, "review_reasons": sorted(set(reasons))}

    def route(self, state):
        return "human_review" if state["review_reasons"] else "compose_answer"

    def human_review(self, state):
        raw = interrupt(
            {
                "reasons": state["review_reasons"],
                "claim": state["parsed"]["claim"],
                "passages": state["passages"],
                "predictions": state["predictions"],
                "response_schema": Review.model_json_schema(),
            }
        )
        review = Review.model_validate(raw)
        return {"review": review.model_dump()}

    def compose_answer(self, state):
        # A reviewer cannot approve a fabricated source or span into the answer.
        if state["validation_errors"]:
            return {"answer": "Unable to answer: citation integrity checks failed.", "status": "blocked"}
        if state.get("review", {}).get("decision") == "reject":
            return {"answer": "Abstained after human review.", "status": "rejected"}
        if not state["passages"]:
            return {"answer": "Insufficient evidence in the retrieved sources.", "status": "abstained"}
        indices = list(range(len(state["passages"])))
        if self.llm:
            plan = self.llm.structured(
                "Select all relevant evidence indices for the final answer. "
                "Include conflicting results. You may reorder but may not drop any evidence.",
                {
                    "claim": state["parsed"]["claim"],
                    "passages": state["passages"],
                    "predictions": state["predictions"],
                },
                AnswerPlan,
            )
            if sorted(plan.evidence_indices) != indices:
                raise ValueError("Answer plan dropped, duplicated or invented evidence")
            indices = plan.evidence_indices
        sources = {s["source_id"]: s for s in state["sources"]}
        lines = [f"Claim: {state['parsed']['claim']}"]
        if state.get("review"):
            lines.append("Human review: approved for display; model labels retained.")
        for i in indices:
            span, pred = state["passages"][i], state["predictions"][i]
            source = sources[span["source_id"]]
            confidence = max(pred["probabilities"])
            title = re.sub(r"[\[\]\n]", " ", source["title"])
            url = source["url"]
            if not url.startswith(("https://", "http://")):
                url = ""  # never render active non-web links from untrusted sources
            lines.append(
                f"- {pred['label']} (model score {confidence:.3f}) [{title}]({url}); "
                f"{source['source_id']}, {source['kind']}, chars {span['start']}:{span['end']}. "
                f"Evidence: {span['quote']}"
            )
        lines.append(
            "Scope: retrieved passages only; exact citation checks do not establish scientific validity."
        )
        return {"answer": "\n".join(lines), "status": "complete"}
