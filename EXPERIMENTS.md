# Recorded experiments — 16 December 2026

## Encoder and supervised baseline

The official SciFact release was downloaded and converted into candidate-document pairs.
The archive SHA-256 is `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`.
Split manifests preserve every prepared-file hash. Labels, claim grouping and rationale
character offsets are covered by tests. Inputs are full abstracts, truncated at 512 tokens.

```bash
python -m training.prepare_scifact
HF_HUB_DISABLE_XET=1 python -m training.train_classifier \
  --model google/bert_uncased_L-2_H-128_A-2 \
  --epochs 6 --learning-rate 0.0001 --batch-size 16 --threads 4
```

The resolved base revision is recorded in `evaluation/results/classifier.json`. Runtime was
about 155 seconds on CPU. Validation, rather than test performance, selected the checkpoint.
The full test has 337 candidate-document pairs, not 337 independent studies.

| Metric | TF-IDF/logistic | Fine-tuned BERT |
| --- | ---: | ---: |
| Accuracy | 0.4629 | 0.6172 |
| Macro-F1 | 0.4406 | 0.4619 |
| Support precision / recall | 0.4000 / 0.3188 | 0.5435 / 0.9058 |
| Contradiction precision / recall | 0.2300 / 0.3239 | 0.0000 / 0.0000 |
| NEI precision / recall | 0.7008 / 0.6953 | 0.7757 / 0.6484 |
| ECE, ten bins | 0.1071 | 0.0635 |
| Multiclass Brier score | 0.6588 | 0.5280 |

The encoder's major failure is class collapse: all 71 contradictions were predicted as
support (60) or insufficient evidence (11). All 129 misclassified pairs are exported in
`evaluation/results/errors_to_review.csv`. Category and reviewer-note fields are blank
because no independent semantic error annotation has been performed. The runtime requires
review for all experimental encoder predictions, irrespective of model score.

![Held-out confusion matrices](evaluation/results/confusion_matrices.png)

The randomly initialized task-head sanity baseline scored 0.1497 macro-F1. It is not a
zero-shot language model and is not evidence that fine-tuning beats an instruction model.

## Zero-shot causal-LM classification

```bash
HF_HUB_DISABLE_XET=1 python -m evaluation.zero_shot
```

This separate run scores one instruction-tuned open model, SmolLM2-135M-Instruct, on ten
randomly selected held-out pairs per class (seed 42). Its weights receive no task updates
for this baseline. A fixed prompt maps A/B/C to the three labels. Scores are next-token
logits normalized over those letters, not probabilities over unrestricted generations.

| System, same 30 examples | Macro-F1 |
| --- | ---: |
| Zero-shot SmolLM2-135M | 0.1441 |
| Saved fine-tuned encoder | 0.4097 |
| Saved TF-IDF/logistic | 0.3404 |

This is a small balanced diagnostic sample, not the full test distribution. It uses one
prompt, one model, and supplied candidate evidence. The two-provider and retrieval-depth
LLM matrix is implemented but has not run. The separate offline depth benchmark contains
three fictional examples and only validates benchmark plumbing.

## LoRA evidence-extraction training check

```bash
HF_HUB_DISABLE_XET=1 python -m training.train_lora \
  --max-steps 4 --limit-train 12 --limit-validation 4 \
  --out models/extractor-lora-smoke
python -m training.evaluate_extractor \
  --checkpoint models/extractor-lora-smoke --limit 4 --max-new-tokens 512 \
  --out evaluation/results/lora_smoke_eval.json
```

TRL SFTTrainer and PEFT LoRA updated an adapter on SmolLM2-135M-Instruct. Rank 8, alpha 16,
dropout 0.05, all linear layers, learning rate 2e-4, micro-batch one, gradient accumulation
eight, completion-only loss. Runtime was about 131 seconds for four optimizer steps.
Targets use independently annotated SciFact rationale sentences, with exact source IDs and
offsets. The adapter and run manifest are included. Base causal-LM weights download separately.

The held-out check used the first four test pairs and generated at most 512 new tokens per
item. **0/4 outputs conformed to the extraction schema**. Three copied input fields rather
than returning `passages`; one was truncated JSON. Gold rationale overlap was zero on the two
positive-evidence examples. This demonstrates training and failure handling, not extraction
quality. Four training steps cannot establish useful task adaptation. Full training, matched
base-versus-adapter evaluation and an independent held-out extraction benchmark remain open.

## Workflow validation and remaining gaps

27 tests cover durable SQLite resume across connections, review routing, missing sources,
conflicting labels, exact Unicode spans, forged citations, invalid probabilities, wrong-paper
attribution, label mapping, API schemas and cache replay. A real saved encoder was loaded into
the graph and classified a SciFact abstract, then paused for review. The synthetic CLI demo
was invoked and resumed in separate processes.

The live Europe PMC request returned HTTP 503; see `live_retrieval_smoke.json`. External
LLM adapters are schema-tested, but no paid model endpoint was called. No full-paper ingestion,
population-level evidence synthesis, clinical validation, production deployment, or independent
human user evaluation has been performed. The notebook and model card describe these bounds.

Next experiments should be specified using training and validation data before looking at
another test result: measure truncation, improve contradiction learning, examine paraphrase
overlap, and evaluate minimal rationale precision in addition to permissive span overlap.
