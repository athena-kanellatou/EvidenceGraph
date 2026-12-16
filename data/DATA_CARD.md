# Data card

SciFact verifies scientific claims against research abstracts. Download:
https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz

Input records are a fixed claim paired with a candidate document's entire abstract. Gold
SUPPORT maps to `supported`; CONTRADICT maps to `contradicted`. Cited documents without an
annotated evidence set map to `insufficient_evidence`. This is a dataset annotation category,
not proof that an intervention has no effect. It does not label every arbitrary sentence in
the paper as insufficient. Conflicting labels for one claim/document are skipped.

Rationale sentence IDs are preserved and converted to exact character offsets after joining
abstract sentences with a single space. No LLM-generated labels enter the encoder experiment.

| Local split | Source | Rows |
| --- | --- | ---: |
| Training | Official training, exact normalized claim groups | 784 |
| Validation | 15% held-out training claim groups, seed 42 | 135 |
| Test | Official development minus exact-claim overlaps | 337 |

The official hidden test is not used. Documents overlap across these claim-disjoint splits.
Near duplicates, related claims and paraphrases may remain. Dataset size, label imbalance,
abstract-only scope and English scientific language limit generalization. Token truncation
can discard evidence beyond 512 input tokens; measure it before interpreting new experiments.

`data/processed/manifest.json` contains counts, label distributions, checksums and overlap
statistics. `data/demo` contains three authored fictional examples for software checks only.
Synthetic fixture metrics are not a scientific benchmark.

Source documentation: https://github.com/allenai/scifact/blob/master/doc/data.md

Licensing: SciFact's published dataset card specifies CC BY-NC 2.0. Preserve attribution and
upstream terms when reusing dataset or model artifacts. See `THIRD_PARTY.md`.
