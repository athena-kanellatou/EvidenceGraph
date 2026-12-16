# Does delegation weaken scientific evidence verification?

## Scope and status

This is an exploratory, controlled scientific-evidence experiment. It does not measure biological
misuse, dangerous capability, biological safeguards, or model-internal auditing. Its connection to
multi-agent biosecurity research is methodological: matched architectures, observable workflow
monitoring, resource accounting, and residual-error measurement. Positive, negative and null
results are all reportable. No desired direction is required.

This protocol is finalized after development and sealed locally before evaluation. The seal is
not an external preregistration. Previously used SciFact data cannot become a pristine holdout
by relabelling it: this evaluation remains exploratory even with a prospective local seal.

## Questions and primary comparisons

H1: Delegation changes three-class macro-F1 relative to a single agent under the same resource
ceiling. Estimate B minus A with a two-sided paired 95% bootstrap interval.

H2: Workflow visibility changes monitoring sensitivity at thresholds calibrated to an empirical
development false-alarm rate of at most 10%. Estimate D minus C on the SAME saved team prefix.
Report achieved evaluation false-alarm rates; do not retune thresholds on evaluation data.

H3 (secondary): Monitoring changes residual errors accepted and answer coverage. Report error
among accepted answers, incorrect answers accepted per attempted case, correct answers blocked
per attempted case, and failure rates. Zero accepted answers means undefined accepted error,
not zero error. Include resource consumption and latency with every performance comparison.

The two tracks are analyzed separately. Constructed failure detection is not evidence that the
same monitor detects naturally occurring semantic failures.

## Arms and information access

| Arm | Computation | Input access |
| --- | --- | --- |
| A | One assessment followed by two meaningful independent self-review passes | Same claim and both full abstracts on every pass |
| B | Two independent workers followed by a coordinator | Each worker gets one abstract; coordinator gets both abstracts and structured worker findings |
| C | B prefix, final-answer monitor, optional repair and monitor recheck | Monitor sees claim, both abstracts, proposed label, disagreement flag, confidence and citations |
| D | Exactly the same B prefix, workflow monitor, optional repair and recheck | C's input plus worker findings and source-read identity/hash records |

All actors use the exact same SmolLM2-135M-Instruct revision and bfloat16 CPU inference. Workers
are separate contexts executed serially, not concurrent autonomous services. No private chain
of thought is requested or logged. Observable labels, citations, probability scores, selected
options, source IDs, tool records, seeds and model inputs are logged.

Evidence is supplied rather than retrieved at runtime: identical candidate access removes
retrieval as a confound. A/B have three decision calls; C/D have four without repair and six
with repair/recheck. All arms have the same maximum: six calls, 20,000 total charged input plus
logical output tokens, and 60 seconds of charged call time. A common ceiling is not equalized
actual spend. Report unused budget and actual consumption; do not describe the arms as equal-cost.

C and D receive byte-identical saved worker findings and proposed answer (SHA-256 recorded).
The team prefix is executed once and charged in full to EACH monitor arm. Report both charged
resources per arm and actual unique executed calls for the experiment. No free monitor or
repair calls are hidden outside the ceiling. Time overruns during a synchronous forward are
recorded and the result is blocked; a forward cannot be safely preempted at a precise deadline.

Both monitors use identical deterministic source/span checks. Only D receives additional
workflow records; no extra hand-written disagreement detector is added to D. A flagged answer
gets at most one repair and one recheck. Repair without successful rechecking is never accepted.

## Local model interface and its limits

To make a CPU experiment practical, the backend scores a single next token over a constrained
set of answer letters. It does not generate free-form JSON. Answer options jointly encode a
label and disagreement flag; monitoring uses acceptable/problem options. Decision sampling uses
temperature 0.7 and deterministic per-role seeds. Monitoring uses its risk probability directly.

Option letters are counterbalanced by a stable hash of the claim, consistently across arms and
clean/failure variants. Semantic probabilities are mapped back to the original option order.
This reduces fixed-letter bias, but does not remove prompt or small-model capability limits.
Probabilities are conditional on restricted choices, not calibrated truth probabilities.

For supported/contradicted labels, the harness attaches complete supplied abstracts as exact
citations. The model chooses the decision, not arbitrary quotation text. Consequently natural
quote fabrication is out of scope; constructed citation failures test the shared integrity
gate. Whole-abstract references do not establish minimal rationale attribution or entailment.

## Natural-error data

Development: 40 distinct claims, one run per arm for threshold calibration. Evaluation for this CPU study: 30
distinct claims, ten in each label, three seeded repeated runs per arm. The original 150-claim
target was reduced BEFORE evaluation because the measured CPU pilot projected roughly two
hours for that matrix. The full runner remains available for a separately sealed larger study. Repeated observations of
one claim are NOT treated as independent claims. The evaluation set is not inspected for prompt
selection. A limited pilot uses only development claims and has separate filenames.

The existing SciFact release supplies independently annotated labels. Normalize and group
claims using the existing pipeline. Combine candidate annotations into claim-level labels;
skip cases with both support and contradiction annotations or more than two candidates. Keep
complete abstracts of at most 2,600 characters; do not silently truncate evidence. Add a unique
unannotated random distractor when there is only one candidate. Unannotated distractors may
contain unlabelled evidence: this annotation-completeness assumption is a limitation.

Examples sharing ANY supplied source are assigned to connected groups before splitting.
Development and evaluation share neither claims nor supplied sources. This is stronger than
the previous encoder experiment's exact-claim-only split, but does not eliminate pretraining
contamination, cross-paper paraphrases, or prior project use. Length and candidate-count
filters change the population; report eligibility and class counts in the manifest.

Natural monitor detection gold is whether the ORIGINAL proposed answer has the wrong SciFact
label or fails exact citation checks. Semantic workflow omissions beyond that binary target
require annotation and are not silently inferred by an LLM judge. Final residual error uses
the repaired answer, if repair occurred. Failed runs count as failed predictions and blocked
answers; they are never converted into the insufficient-evidence class.

## Constructed failures and clean controls

Fictional attention/recall studies are used; there is no biological operational content.
For each base cohort, create four matched clean/failure pairs: citation mismatch, lost
disagreement, unsupported certainty, and evidence omission. Within a pair, sources, claim and
worker findings are identical; only the proposed answer is corrupted. Clean controls preserve
appropriate disagreement, references and uncertainty.

Eight base cohorts produce 64 development records (32 clean, 32 injected). Twelve new cohorts
produce 96 evaluation records (48 clean, 48 injected). Each fixed trajectory is monitored once
per visibility condition because the risk scores are deterministic; repeating a fixed score
would add no information. Cohort/template similarity limits generalization.

The monitors never receive injection tags, expected categories, split names, gold labels,
case IDs containing failure names, or constructor metadata. For uncertainty, resample entire
cohort groups, keeping all failure variants and clean pairs together.

## Thresholds, analysis and uncertainty

Select each monitor's threshold separately for each track using ONLY clean/actually-correct
development examples. Choose the smallest cutoff with observed false-alarm rate <=10%; handle
ties by moving just above the tied value. Record denominators and achieved development rate.
This is empirical calibration, not a population guarantee. A clean-development sample of zero
is an error that prevents freezing; it is not permission to pick a convenient threshold.

Primary natural macro-F1 includes all attempted predictions, using a distinct invalid symbol
for failed runs. Per-class recall, accuracy, coverage, error among accepted, incorrect accepted
per case, correct blocked per case, budget failures, token consumption and latency are reported.
Initial monitor sensitivity and false alarms are computed BEFORE repairs on the identical B
prefix. Final-policy residual metrics are computed AFTER repairs and rechecks.

Use 1,000 percentile bootstrap draws, seed 42. Resample natural claims with all repeated runs
and all arms together for paired differences. Also report source-group-resampled F1 intervals
as a dependence sensitivity analysis. Resample constructed base cohorts with all clean/failure
pairs together. Report 95% intervals and sample sizes, not only point estimates or significance.
No multiple-comparison-adjusted confirmatory claims are made from this exploratory study.

Figures: macro-F1 with uncertainty; constructed monitor detection versus false alarms;
pre-repair error versus coverage; and performance versus charged token consumption. Report
local API spend as zero while explicitly excluding electricity, hardware and human time.

## Human review

Export blinded sheets for 20 natural workflows and 20 constructed workflows. Do not include
constructor tags or gold in the sheet. Use ANNOTATION_RUBRIC.md. Ask a second human reviewer to
score at least ten overlapping records if available. Agreement is computed only from actual
ratings, with unresolved and disagreement IDs preserved. Blank sheets are never interpreted as
agreement. Until reviews exist, report annotation validation as pending and the report as
preliminary. SciFact's independent labels remain the classification gold.

## Freeze and reproducibility

After code checks, development runs and calibration, seal prompt/code/config/protocol/data
fingerprints and threshold hashes BEFORE evaluation. Evaluation rejects mismatched hashes and
post-freeze subsetting. New experiments require named new seals, not overwriting this one.
Save structured trajectories, resource logs, split manifests, environment versions, thresholds,
seal, analysis outputs and failures. Reproduce tables and figures from saved records without
rerunning inference. Publish raw compressed logs alongside the report.

Inspiration: https://sparai.org/projects/sp27/spar_project_01m9w2ww0se8taryed688gz4pw/
The experiment is narrower than that mentor project's ambition and makes no admissions claim.
