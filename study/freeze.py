"""Write a local protocol seal AFTER development and BEFORE evaluation; not external preregistration."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from agent.tools import write_json
from study.backend import digest
from study.run import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/study/experiment.json")
    parser.add_argument("--data", default="data/study")
    parser.add_argument("--thresholds", default="research/delegation/thresholds.json")
    parser.add_argument("--out", default="research/delegation/freeze.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    thresholds = json.loads(Path(args.thresholds).read_text())
    out = Path(args.out)
    if out.exists():
        raise ValueError("Seal already exists; preserve it and create a named new protocol version")
    write_json(
        out,
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "backend": "local",
            "natural": fingerprint(config, Path(args.data) / "natural_evaluation.jsonl"),
            "constructed": fingerprint(config, Path(args.data) / "constructed_evaluation.jsonl"),
            "thresholds_sha256": digest(thresholds),
            "status": "Local prospective seal; exploratory reused dataset, not external preregistration.",
        },
    )


if __name__ == "__main__":
    main()
