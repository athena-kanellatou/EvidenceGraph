# EvidenceGraph

**New research extension:** [Controlled delegation and monitoring study](research/delegation/README.md)
compares a single agent, an agent team, and two monitoring visibility conditions. It includes a
prospectively sealed exploratory protocol, matched trajectories, resource ceilings, constructed
failure controls, paired uncertainty, and reproducible analysis. See the study report for actual
results and limits; this does not demonstrate biosecurity effectiveness.

An evidence-grounded research assistant that retrieves scientific abstracts, classifies a
fixed claim against evidence, validates exact citations, and pauses for review in LangGraph.

**This project includes a real fine-tuned encoder and measured results.** It also includes
a synthetic offline demo, a reproducible SciFact data pipeline, a multi-model benchmark runner,
and an optional causal-LM LoRA extraction experiment. The current encoder is experimental:
it missed the contradiction class in the held-out run and requires review for every answer.

## What has actually run

| Component | Status |
| --- | --- |
| SciFact preparation and exact-claim leakage checks | Executed; manifests and hashes included |
| Pretrained compact BERT fine-tuning | Executed, six epochs on CPU; saved weights included in the delivered archive |
| TF-IDF/logistic and encoder comparison | Measured on 337 held-out claim–abstract pairs |
| LangGraph workflow and durable SQLite review | Executed and tested |
| Offline retrieval-depth benchmark | Executed on explicitly synthetic fixtures |
| Zero-shot open-model comparison | Measured on 30 stratified held-out pairs; see below |
| LLM parsing, extraction, and answer-plan adapters | Implemented; provider comparisons need endpoints and keys |
| LoRA extraction | Four-step training check completed; 0/4 valid held-out extraction outputs |
| Independent user study or clinical validation | Not performed |

## Quick start

Python 3.10+; Python 3.12 was used for the recorded run. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q

evidencegraph 'Attention training improved attention scores in adults.' \
  --depth 1 --thread example --output runs/pending.json
```

The demo uses fictional papers, a conservative lexical baseline, and no paid API. It pauses
with `awaiting_review` and a thread ID. Inspect the passages and predictions in the JSON file,
then resume the same thread and database from a separate process:

```bash
evidencegraph --resume approve --note 'Reviewed the synthetic example.' \
  --thread example --output runs/answer.json
```

Use a new thread ID for another question. `--resume reject` produces an abstention. Approval
allows display of the model's existing labels; it does not change predictions. Invalid source
IDs, quotes, and offsets remain blocked after approval. Test fixtures use scripted approvals,
which are not independent human annotations.

## Workflow

```mermaid
flowchart TD
  P["Parse question"] --> R["Retrieve sources"]
  R --> E["Extract passages"]
  E --> C["Classify evidence"]
  C --> V["Validate citations"]
  V -->|"Review required"| H["Checkpoint and interrupt"]
  V -->|"Checks pass"| A["Compose cited answer"]
  H -->|"Resume decision"| A
```

`parse_question` fixes one proposition and optional population, intervention, outcome and paper
ID. `extract_claims` selects evidence for that proposition; it does not silently rewrite the
claim. Without an LLM, the input must already be a proposition and each full abstract becomes
one passage. With an LLM, Pydantic validates structured parsing, extraction, and answer planning.

The answer uses an LLM-selected evidence order with deterministic factual rendering. This
deliberate constraint keeps labels and references bound to validated state; free-form LLM prose
is not treated as citation-validated. The graph's topology and routing are fixed, while model
outputs may vary. Quote checks establish source integrity, not entailment or scientific truth.

Missing evidence, low confidence, conflicting labels, invalid citations and experimental model
status trigger review. The in-memory checkpointer is for tests; the CLI uses SQLite persistence.

## Real encoder experiment

Base checkpoint: `google/bert_uncased_L-2_H-128_A-2` (a compact BERT encoder).
The task is **claim + candidate abstract classification**, using independently annotated
SciFact evidence. This is not an end-to-end search score.

| System | Accuracy | Macro-F1 | Contradiction recall |
| --- | ---: | ---: | ---: |
| TF-IDF + balanced logistic regression | 0.463 | 0.441 | 0.324 |
| Pretrained encoder + random task head (sanity check only) | See raw results | 0.150 | See raw results |
| Fine-tuned compact BERT | 0.617 | 0.462 | 0.000 |

The gain in macro-F1 is small, and the zero contradiction recall is a major failure. Do not
present this model as a reliable scientific verifier. Raw probabilities are not calibrated
certainty; the evaluation reports ECE and multiclass Brier score to expose this limitation.
The random-head result is not a zero-shot LLM comparison.

A separate zero-shot SmolLM2-135M comparison used a fixed, balanced 30-example subset
(ten examples per class, seed 42). On those same examples, macro-F1 was 0.144 for the
zero-shot causal LM, 0.410 for the fine-tuned encoder and 0.340 for TF-IDF. These small-subset
scores cannot be compared directly to the full 337-example table. The zero-shot classifier
scores A/B/C next-token logits without task demonstrations; it does not use a trained adapter.
See `evaluation/results/zero_shot.json` and run `python -m evaluation.zero_shot` to reproduce.

The official SciFact train set is split by normalized exact claim into 784 training and 135
validation pairs. Official development labels supply the local held-out test: 337 pairs after
removing two exact-claim overlaps. The official hidden test set is not used. There are 162
documents shared between training and test; this protocol evaluates new claims, not unseen
documents. Paraphrase leakage remains possible. See `data/DATA_CARD.md`.

### Reproduce training

```bash
# CPU-only PyTorch first, to avoid installing GPU libraries on a CPU machine:
python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train]'
python -m training.prepare_scifact
python -m training.train_classifier \
  --model google/bert_uncased_L-2_H-128_A-2 \
  --revision 30b0a37ccaaa32f332884b96992754e246e48c5f \
  --epochs 6 --learning-rate 0.0001 --batch-size 16 --threads 4
```

`requirements-tested.txt` records the tested dependency versions. The dataset manifest records
the downloaded archive checksum and prepared split hashes; compare those when reproducing.
Results can differ across library versions and hardware. Training selects the best checkpoint
by validation macro-F1; test metrics are calculated after selection.

Use the included checkpoint in the workflow:

```bash
evidencegraph 'Attention training improved attention scores in adults.' \
  --checkpoint models/classifier --depth 1 --thread encoder-example
python -m training.evaluate_classifier --checkpoint models/classifier
```

The downloadable project archive includes model weights and tokenizer, not optimizer checkpoints.
The GitHub source repository includes training code and measured results; model weights and
downloaded data are ignored by Git. Run the training commands above to recreate them.

## Live abstracts and local corpora

```bash
evidencegraph 'Does attention training improve attention in adults?' \
  --live --llm-model YOUR_MODEL --llm-url https://YOUR_ENDPOINT/v1 \
  --checkpoint models/classifier --thread live-example
```

Set `EG_API_KEY` in your environment if your endpoint needs authentication. The adapter uses a
chat-completions-compatible JSON endpoint. No keys are included or written to result files.
Provider-specific capabilities can differ; unsupported JSON mode fails visibly.

Europe PMC retrieval searches open-access records and uses abstracts with provenance URLs,
not full papers. Responses are cached for replay. `--source-id MED:12345678` constrains a live
query to that exact record. Local corpora use JSONL objects with `source_id`, `title`, `url`,
`text`, and `kind`; a supplied source ID selects that paper even without lexical overlap.
Local discovery uses TF-IDF. Network failures are surfaced, never replaced with synthetic data.

## Evaluation matrix

```bash
python -m evaluation.benchmark --out evaluation/results/demo_benchmark.json
python -m evaluation.export_benchmark
```

For real claim-level evaluation, pass `--data data/processed/benchmark.jsonl` and
`--corpus data/processed/corpus.jsonl`. Edit `configs/benchmark_llm.json` with two actual model
IDs and set its named URL/key environment variables, then run:

```bash
python -m evaluation.benchmark --config configs/benchmark_llm.json \
  --data data/processed/benchmark.jsonl --corpus data/processed/corpus.jsonl \
  --out evaluation/results/llm_benchmark.json
```

This compares closed-book direct prompting with retrieved evidence, two model endpoints,
and retrieval depths 1 and 3. It records malformed output rate, valid-output classification
metrics, exact citation integrity, gold-span overlap and joint label-plus-attribution success.
Closed-book truth judgement and evidence-conditioned judgement are different tasks; interpret
the comparison with that distinction in mind. Whole-abstract overlap is a permissive attribution
proxy and can inflate scores. Use the error taxonomy for semantic review of wrong-paper,
negation, null-result and unsupported-conclusion failures. No paid provider evaluation has run.

## Optional LoRA extraction

```bash
python -m pip install -e '.[train,lora]'
python -m training.train_lora
python -m training.evaluate_extractor --checkpoint models/extractor-lora
evidencegraph 'Attention training improved attention scores in adults.' \
  --checkpoint models/classifier --extractor-checkpoint models/extractor-lora \
  --thread lora-example
```

This uses TRL supervised fine-tuning and PEFT LoRA on a small causal LM. Targets are SciFact's
annotated rationale sentences with exact character spans; NEI targets have no passages.
The extractor must return schema-valid JSON, and the graph still validates every citation.
The bundled `models/extractor-lora-smoke` adapter completed only four optimizer steps on
12 examples and returned no valid extraction outputs in a four-example held-out check.
It is a training-path demonstration, not a usable extractor. The default workflow uses
full abstracts or an optional external LLM instead of that adapter.
Runtime passage extraction differs from the encoder's whole-abstract training input, so it
needs its own end-to-end evaluation. See `EXPERIMENTS.md` for measured versus unmeasured work.

## Repository map

| Path | Purpose |
| --- | --- |
| `agent/` | Schemas, adapters, retrieval, model inference, nodes, graph and CLI |
| `training/` | SciFact preparation, encoder training/evaluation, optional LoRA training/evaluation |
| `evaluation/` | Metrics, benchmark matrix, error taxonomy, results and error examples |
| `data/demo/` | Explicitly fictional offline fixtures |
| `configs/` | Offline and optional endpoint experiment specifications |
| `tests/` | Citation failure, review, persistence, adapters, metrics and data mapping tests |
| `notebooks/` | Recorded-results walkthrough |
| `models/` | Locally saved research checkpoints, included in the delivered archive |

Source code is MIT. SciFact data and the bundled research checkpoint have separate upstream
terms; see `THIRD_PARTY.md`. Documentation and API references are listed in `REFERENCES.md`.

The live Europe PMC smoke request returned HTTP 503 in this session. Its adapter is covered
by mocked response/cache tests; successful live retrieval has not been demonstrated here.
