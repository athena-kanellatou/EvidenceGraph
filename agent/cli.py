"""Durable CLI: use the same SQLite path and thread ID when resuming."""

import argparse
import json
import os
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent.classifiers import ConservativeBaseline, HFClassifier
from agent.graph import build_graph
from agent.llm import JsonLLM
from agent.tools import EuropePMCRetriever, LocalRetriever, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--corpus", default="data/demo/corpus.jsonl")
    parser.add_argument("--live", action="store_true", help="Use Europe PMC abstracts")
    parser.add_argument("--checkpoint", help="Fine-tuned encoder directory")
    parser.add_argument("--extractor-checkpoint", help="Optional local LoRA adapter directory")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-url", default=os.getenv("EG_LLM_URL", "http://localhost:11434/v1"))
    parser.add_argument("--source-id")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--db", default="runs/checkpoints.sqlite")
    parser.add_argument("--thread")
    parser.add_argument("--resume", choices=["approve", "reject"])
    parser.add_argument("--note")
    parser.add_argument("--output", default="runs/answer.json")
    args = parser.parse_args()
    if args.resume and (not args.thread or not args.note):
        parser.error("--resume requires --thread and --note")
    if not args.resume and not args.question:
        parser.error("supply a question or --resume")
    retriever = EuropePMCRetriever() if args.live else LocalRetriever(args.corpus)
    classifier = HFClassifier(args.checkpoint) if args.checkpoint else ConservativeBaseline()
    llm = JsonLLM(args.llm_model, args.llm_url) if args.llm_model else None
    extractor = None
    if args.extractor_checkpoint:
        from agent.extractors import LoraExtractor

        extractor = LoraExtractor(args.extractor_checkpoint)
    config = {"configurable": {"thread_id": args.thread or uuid.uuid4().hex}}
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(args.db) as saver:
        graph = build_graph(
            retriever,
            classifier,
            llm=llm,
            checkpointer=saver,
            k=args.depth,
            threshold=args.threshold,
            source_id=args.source_id,
            extractor=extractor,
        )
        snapshot = graph.get_state(config)
        if args.resume and not snapshot.next:
            parser.error("thread has no pending review")
        if not args.resume and snapshot.values:
            parser.error("thread already exists; choose a fresh ID or resume")
        request = (
            Command(resume={"decision": args.resume, "note": args.note})
            if args.resume
            else {"question": args.question}
        )
        result = graph.invoke(request, config)
        if "__interrupt__" in result:
            result["interrupts"] = [x.value for x in result.pop("__interrupt__")]
            result["status"] = "awaiting_review"
        result["thread_id"] = config["configurable"]["thread_id"]
        result["runtime"] = {
            "classifier": classifier.name,
            "llm": args.llm_model,
            "depth": args.depth,
            "threshold": args.threshold,
        }
        write_json(args.output, result)
        print(
            result.get("answer", json.dumps({"status": result["status"], "thread_id": result["thread_id"]}))
        )


if __name__ == "__main__":
    main()
