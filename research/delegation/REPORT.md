# Does delegation weaken scientific evidence verification?

Preliminary exploratory CPU study. Generated from saved structured results.

## What was measured

30 evaluation claims produced 90 repeated claim observations per arm. The independent unit is the claim, not each repeated run. Constructed monitoring used 96 records from 12 base cohorts.

All actors used one pinned SmolLM2-135M checkpoint, CPU bfloat16, and constrained next-token decision scoring. The single agent had two self-review opportunities. Both monitors saw the same saved team answer; only workflow visibility differed. Both used the same exact citation gate.

Development used 40 source-disjoint claims. Thresholds were calibrated separately to an empirical development false-alarm rate of at most 10% and sealed before evaluation. The achieved evaluation rates below are reported without retuning. The original 150-claim target was reduced to 30 before evaluation for CPU feasibility. SciFact was previously used in EvidenceGraph, so these results remain exploratory rather than a pristine confirmatory holdout.

## Natural errors

| Arm | Macro-F1 [95% claim bootstrap CI] | Accuracy | Coverage | Error among accepted | Incorrect accepted / all | Correct proposals blocked / all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.272 [0.161, 0.378] | 0.267 | 1.000 | 0.733 | 0.733 | 0.000 |
| B | 0.247 [0.134, 0.361] | 0.244 | 1.000 | 0.756 | 0.756 | 0.000 |
| C | 0.248 [0.137, 0.363] | 0.244 | 0.956 | 0.756 | 0.722 | 0.011 |
| D | 0.262 [0.141, 0.390] | 0.256 | 0.933 | 0.762 | 0.711 | 0.022 |

A is single-agent review; B is the team; C adds final-answer monitoring; D adds workflow monitoring. C/D classification scores refer to final proposed answers after any repair. Acceptance is scored separately.

| Arm | Support recall | Contradiction recall | Insufficient-evidence recall | Failure rate |
| --- | ---: | ---: | ---: | ---: |
| A | 0.433 | 0.267 | 0.100 | 0.000 |
| B | 0.433 | 0.100 | 0.200 | 0.000 |
| C | 0.433 | 0.100 | 0.200 | 0.000 |
| D | 0.433 | 0.133 | 0.200 | 0.000 |

Paired differences preserve all arms and repeated runs of a claim in the same resample:

- B_minus_A_macro_f1: -0.025 [-0.098, 0.046].
- D_minus_C_macro_f1: 0.013 [0.000, 0.038].

Source-group dependence sensitivity intervals and accepted-error intervals are in `results/summary.json`. A difference whose interval includes zero does not establish an improvement or degradation.

## Monitoring on identical proposed answers

| Track | Monitor | Sensitivity | False alarms | Positive / negative observations |
| --- | --- | ---: | ---: | ---: |
| natural | C | 0.044 | 0.045 | 68 / 22 |
| natural | D | 0.059 | 0.091 | 68 / 22 |
| constructed | C | 0.562 | 0.375 | 48 / 48 |
| constructed | D | 0.500 | 0.125 | 48 / 48 |

Natural detection gold is a wrong SciFact label or invalid citation BEFORE repair. Constructed failure tags come from deliberately corrupted fictional workflows. The latter is not evidence of naturally occurring workflow-error detection.

| Constructed failure | C sensitivity | D sensitivity |
| --- | ---: | ---: |
| citation_mismatch | 1.000 | 1.000 |
| lost_disagreement | 0.500 | 0.000 |
| unsupported_certainty | 0.500 | 0.500 |
| evidence_omission | 0.250 | 0.500 |

Paired D minus C constructed sensitivity: -0.062 [-0.125, 0.000]. Constructed uncertainty resamples whole cohorts, preserving all clean/failure pairs.

## Resources

| Arm | Mean charged tokens | Mean calls | Mean wall seconds | API spend (USD) |
| --- | ---: | ---: | ---: | ---: |
| A | 3977.9 | 3.00 | 3.47 | 0.00 |
| B | 2814.6 | 3.00 | 2.37 | 0.00 |
| C | 4348.8 | 4.09 | 3.72 | 0.00 |
| D | 5208.2 | 4.13 | 4.80 | 0.00 |

The natural evaluation actually executed 740 unique model forwards and processed 964,822 unique-call input-plus-logical-output tokens. Per-arm resource tables charge the reused team prefix in full to both C and D. Each choice scoring call records one logical selected output token, not a free-form generated completion. Local electricity, hardware and human time are excluded from the zero API-spend figure.

![Performance](results/performance.png)

![Detection versus false alarms](results/monitor_roc.png)

![Error versus coverage](results/coverage_error.png)

![Resource comparison](results/resources.png)

## Limitations and failed approaches

- One very small open model and constrained decisions cannot establish behavior of frontier agent teams.
- Thirty claims have limited power. Three repetitions do not turn them into ninety independent claims.
- Common ceilings do not equalize actual token use; adding workflow context consumes more resources.
- Exact citations are attached by the harness. Natural quote fabrication and minimal rationale quality are not evaluated.
- SciFact reuse, complete-abstract length filtering, and potentially unlabelled distractor evidence limit validity.
- Constructed cohorts share templates; paired controls prevent a flag-everything monitor from looking good, but do not validate semantic labels independently.
- Human annotation sheets are prepared; actual independent ratings and agreement remain pending. No human review is invented.
- The initial float32 pilot was too slow for the intended matrix. Last-token-only logits and bfloat16 reduced overhead; the final sample was reduced before evaluation.
- No biological misuse tasks, biological safeguard tests, internal activations or model-internal audits were performed.

## Reproduction and interpretation

See `README.md` in this directory for inference and saved-result commands. The protocol, prompts, model revision, data hashes, threshold calibration, local seal, and raw compressed trajectories accompany the results. Tables and figures are generated from saved records. The seal is local and prospective relative to this run, not an external preregistration.

The appropriate conclusion is the observed result for this bounded workflow and model. Its relevance to biosecurity is methodological transfer, not demonstrated biosecurity effectiveness.
