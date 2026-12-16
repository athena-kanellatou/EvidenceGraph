"""Prepare document-level claim/evidence pairs using the official SciFact annotations."""

import argparse
import hashlib
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import httpx
from sklearn.model_selection import GroupShuffleSplit

from agent.tools import sha256, write_json

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
MAP = {"SUPPORT": "supported", "CONTRADICT": "contradicted"}


def claim_key(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def pairs(claims, corpus):
    rows = []
    for claim in claims:
        evidence = claim.get("evidence", {})
        doc_ids = set(claim.get("cited_doc_ids", [])) | {int(x) for x in evidence}
        for doc_id in sorted(doc_ids):
            annotations = evidence.get(str(doc_id), [])
            labels = {a["label"] for a in annotations}
            if len(labels) > 1:
                # Do not silently flatten contradictory annotations.
                continue
            label = MAP[next(iter(labels))] if labels else "insufficient_evidence"
            doc = corpus[doc_id]
            sentence_ids = sorted({s for a in annotations for s in a["sentences"]})
            gold_spans = []
            for sentence_id in sentence_ids:
                start = sum(len(sentence) + 1 for sentence in doc["abstract"][:sentence_id])
                sentence = doc["abstract"][sentence_id]
                gold_spans.append(
                    {
                        "source_id": str(doc_id),
                        "quote": sentence,
                        "start": start,
                        "end": start + len(sentence),
                    }
                )
            rows.append(
                {
                    "id": f"{claim['id']}:{doc_id}",
                    "claim_id": str(claim["id"]),
                    "claim": claim["claim"],
                    "claim_key": claim_key(claim["claim"]),
                    "source_id": str(doc_id),
                    "evidence": " ".join(doc["abstract"]),
                    "label": label,
                    "rationale_sentences": sentence_ids,
                    "gold_spans": gold_spans,
                }
            )
    return rows


def prepare(archive_bytes, out, seed=42):
    out = Path(out)
    required = {"corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"}
    records = {}
    # Read only exact expected files, never extract arbitrary archive paths.
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if name in required and member.isfile():
                records[name] = [json.loads(line) for line in archive.extractfile(member) if line.strip()]
    if records.keys() != required:
        raise ValueError("Archive missing required SciFact files")
    corpus = {r["doc_id"]: r for r in records["corpus.jsonl"]}
    train_all = pairs(records["claims_train.jsonl"], corpus)
    official_dev = pairs(records["claims_dev.jsonl"], corpus)
    # Local validation is separate from the official dev set used as held-out test.
    groups = [r["claim_key"] for r in train_all]
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(train_all, groups=groups)
    )
    splits = {"train": [train_all[i] for i in train_idx], "validation": [train_all[i] for i in val_idx]}
    seen = set(groups)
    splits["test"] = [r for r in official_dev if r["claim_key"] not in seen]
    for name, rows in splits.items():
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # Keep the corpus separate from gold claim labels for retrieval experiments.
    (out / "corpus.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "source_id": str(d["doc_id"]),
                    "title": d["title"],
                    "text": " ".join(d["abstract"]),
                    "url": "https://github.com/allenai/scifact",
                    "kind": "abstract",
                }
            )
            + "\n"
            for d in corpus.values()
        )
    )
    # SciFact IDs are corpus-local. The URL links to corpus provenance, not a paper.
    report = {
        "dataset": "SciFact",
        "source": URL,
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "seed": seed,
        "protocol": "official train split by normalized exact claim; official dev as test",
        "dropped_dev_pairs_overlapping_train_claims": len(official_dev) - len(splits["test"]),
        "limitations": [
            "Exact-claim disjointness does not rule out paraphrase leakage.",
            "Documents can overlap across splits; this tests new claims, not new documents.",
            "NEI denotes unannotated cited documents, not proof of no effect.",
            "Input is a whole abstract; truncation can lose relevant evidence.",
        ],
        "splits": {
            name: {
                "rows": len(rows),
                "labels": dict(Counter(r["label"] for r in rows)),
                "sha256": sha256(out / f"{name}.jsonl"),
            }
            for name, rows in splits.items()
        },
        "document_overlap_train_test": len(
            {r["source_id"] for r in splits["train"]} & {r["source_id"] for r in splits["test"]}
        ),
    }
    write_json(out / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.archive:
        data = Path(args.archive).read_bytes()
    else:
        response = httpx.get(URL, follow_redirects=True, timeout=90)
        response.raise_for_status()
        data = response.content
        Path("data/raw").mkdir(parents=True, exist_ok=True)
        Path("data/raw/scifact.tar.gz").write_bytes(data)
    print(json.dumps(prepare(data, args.out, args.seed), indent=2))


if __name__ == "__main__":
    main()
