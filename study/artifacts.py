"""Deterministic compressed raw logs with checksummed, path-checked replay."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from agent.tools import write_json


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths = [
        root / "runs/study" / f"{name}{suffix}"
        for name in [
            "development_natural",
            "development_constructed",
            "evaluation_natural",
            "evaluation_constructed",
        ]
        for suffix in [".jsonl", ".meta.json"]
    ]
    paths += [
        root / "data/study" / name
        for name in [
            "natural_development.jsonl",
            "natural_evaluation.jsonl",
            "constructed_development.jsonl",
            "constructed_evaluation.jsonl",
            "manifest.json",
        ]
    ]
    records = []
    for path in paths:
        raw = path.read_bytes()
        filename = path.relative_to(root).as_posix().replace("/", "__") + ".gz"
        compressed = gzip.compress(raw, mtime=0)
        (destination / filename).write_bytes(compressed)
        records.append(
            {
                "file": filename,
                "target": str(path.relative_to(root)),
                "raw_sha256": sha(raw),
                "compressed_sha256": sha(compressed),
                "raw_bytes": len(raw),
                "compressed_bytes": len(compressed),
            }
        )
    write_json(
        destination / "manifest.json",
        {
            "format": "gzip-per-file-v1",
            "files": records,
            "scope": "Actual model trajectories and supplied data; not private model reasoning.",
        },
    )
    return records


def unpack(source, root):
    source, root = Path(source), Path(root).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    for item in manifest["files"]:
        relative = Path(item["target"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parts[:2] not in {("data", "study"), ("runs", "study")}
        ):
            raise ValueError("Artifact target outside approved data/run paths")
        filename = Path(item["file"])
        if filename.name != str(filename):
            raise ValueError("Artifact source must be a basename")
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Artifact target escapes project through a symlink")
        compressed = (source / filename).read_bytes()
        if sha(compressed) != item["compressed_sha256"]:
            raise ValueError("Compressed artifact checksum mismatch")
        raw = gzip.decompress(compressed)
        if sha(raw) != item["raw_sha256"]:
            raise ValueError("Raw artifact checksum mismatch")
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite different experiment bytes at {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return len(manifest["files"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "unpack"])
    parser.add_argument("--artifacts", default="research/delegation/artifacts")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    result = pack(args.root, args.artifacts) if args.action == "pack" else unpack(args.artifacts, args.root)
    print(json.dumps({"files": len(result) if isinstance(result, list) else result}))


if __name__ == "__main__":
    main()
