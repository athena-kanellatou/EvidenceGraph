# Controlled delegation and monitoring study

Four matched systems test whether splitting scientific evidence assessment changes reliability,
and whether a monitor benefits from seeing worker findings. This extends EvidenceGraph's
existing schemas, citation checks, SciFact data pipeline and LangGraph orchestration.

Read `PROTOCOL.md` before running inference. `REPORT.md` is generated from saved results after
evaluation; `FINDINGS.md` gives a bounded interpretation. Human review remains a separate,
explicit requirement; blank sheets are not ratings.

## Install and prepare

From the repository root, using the Python environment described in the main README:

```bash
python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train,dev,viz]'
python -m training.prepare_scifact
python -m study.data
python -m pytest -q
```

The recorded study uses a 40-claim development set and a 30-claim balanced evaluation subset
of a separately saved 150-claim candidate pool. It is an exploratory CPU study, reduced before
evaluation after a cost pilot. All supplied abstracts remain complete, and development/evaluation
source documents are disjoint. The data manifest documents filters, hashes and prior reuse.

## Four runnable configurations

| Config | System |
| --- | --- |
| `configs/study/A.json` | Single agent with draft and two self-reviews |
| `configs/study/B.json` | Two workers and coordinator |
| `configs/study/C.json` | Team plus final-answer monitor |
| `configs/study/D.json` | Team plus full-workflow monitor |

All inherit the same pinned model and ceilings from `configs/study/experiment.json`. For example:

```bash
python -m study.run --config configs/study/A.json --stage pilot \
  --limit 3 --repeats 1 --out runs/study/single_pilot.jsonl
```

The primary comparison runs all four arms with one command, reusing an identical team prefix
for C/D. Independently run configurations are for diagnostics, not the matched monitor test.

## Reproduce inference

```bash
python -m study.run --stage development --track natural --repeats 1 \
  --out runs/study/development_natural.jsonl
python -m study.run --stage development --track constructed --repeats 1 \
  --out runs/study/development_constructed.jsonl
python -m study.analyze calibrate \
  --natural runs/study/development_natural.jsonl \
  --constructed runs/study/development_constructed.jsonl
python -m study.freeze
python -m study.run --stage evaluation --track natural --repeats 3 \
  --out runs/study/evaluation_natural.jsonl
python -m study.run --stage evaluation --track constructed --repeats 1 \
  --out runs/study/evaluation_constructed.jsonl
```

Do not overwrite a historical seal. For a new environment or changed protocol, use a named new
seal with `study.freeze --out PATH` and `study.run --seal PATH`, preserving the original artifacts.
The recorded local fingerprint binds source-file paths as well as installed versions; moving
the checkout therefore requires a new named local seal. Saved-result analysis is portable and
does not require recreating the historical execution path.
Resume only the same immutable experiment: completed claim/repeat units are skipped, and
incompatible sidecar metadata is rejected. Evaluation does not allow post-freeze subsetting.

The local backend performs constrained next-token scoring, not unrestricted JSON generation.
One logical output token is charged for each choice. Decision sampling is seeded; monitor
scores on fixed constructed trajectories are deterministic, so repeated identical monitor
calls would add no information. API spend is zero; hardware/electricity are excluded.

## Reproduce analysis without model inference

If using published compressed artifacts, first unpack their JSONL files into `runs/study` and
the split data into `data/study`. The sidecar metadata accompanies each result file. Checksums
are verified, and different existing experiment files are never silently overwritten.

```bash
python -m study.artifacts unpack
python -m study.analyze report \
  --natural runs/study/evaluation_natural.jsonl \
  --constructed runs/study/evaluation_constructed.jsonl
python -m study.report
```

This creates the metric table, paired confidence intervals, four figures and research report.
Resampling keeps each claim's repetitions and all arm outcomes together. Constructed confidence
intervals keep every cohort's clean/failure pairs together. Source-group intervals supplement
the primary claim bootstrap. Inspect complete per-call records instead of treating a smooth
plot as evidence of semantic correctness.

## Annotation and agreement

```bash
python -m study.review export --input runs/study/evaluation_natural.jsonl \
  --out research/delegation/review/natural.csv --n 20
python -m study.review export --input runs/study/evaluation_constructed.jsonl \
  --out research/delegation/review/constructed.csv --n 20
python -m study.review agreement --input reviewer_1.csv --second reviewer_2.csv \
  --out research/delegation/review/agreement.json
```

Keep the `.mapping.json` files hidden from reviewers until initial ratings are complete. Use
`ANNOTATION_RUBRIC.md`, preserve unresolved cases, and obtain an independent second reviewer
for a subset if possible. No such review is claimed until real completed ratings exist.

## Interpretation

This is a controlled comparison of a small local model on benign evidence workflows. A common
resource ceiling does not mean equal actual use. Source/span integrity does not prove semantic
support. Constructed failure detection does not validate natural-error detection. Findings
transfer to biosecurity research only as methods, not measured biosecurity effectiveness.

Natural monitoring false alarms are defined relative to classification/citation correctness.
A flag on a correct label may still identify a real workflow problem; completed human workflow
annotation is needed to decide whether such a block was unnecessary. The natural arm uses
harness-attached full-abstract citations, so free-form quotation and omission failures are not
generatively tested there. Also, extra workflow visibility increases prompt length; a future
length-matched sham-context control would help isolate the value of the information itself.

After evaluation, `python -m research.delegation.analyze_cases` exports deterministic post-hoc
review candidates. These examples do not establish the prevalence or cause of semantic errors.
