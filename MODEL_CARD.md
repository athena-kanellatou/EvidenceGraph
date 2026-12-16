# EvidenceGraph compact encoder

Base: `google/bert_uncased_L-2_H-128_A-2`, revision
`30b0a37ccaaa32f332884b96992754e246e48c5f`.

Task: three-way claim/evidence classification. Label order is `supported`, `contradicted`,
`insufficient_evidence`. Input is a claim and full candidate abstract; token limit 512.

Fine-tuned six epochs with AdamW via Hugging Face Trainer, batch size 16, learning rate 1e-4,
seed 42, four CPU threads. All encoder parameters were eligible for training. Checkpoint
selection uses validation macro-F1, with the selected epoch and logs in the results JSON.
No provider LLM was involved in this training or annotation.

Held-out accuracy 0.6172; macro-F1 0.4619; contradiction recall 0.0000. The model predicts no
contradicted examples in the held-out run. This failure makes autonomous support assessment
inappropriate. The runtime keeps all experimental encoder outputs behind the review step.

Raw confidence scores are not calibrated probabilities of scientific truth. ECE and Brier
measure classification calibration on this split only. The model cannot assess study quality,
causality, publication bias or clinical applicability. Evaluation assumes gold candidate
abstracts; retrieval failures are a separate problem.

Intended use: reproducible research engineering, error analysis, and portfolio demonstration.
The model is not validated for clinical decisions or unattended literature assessment.
No claims are made about production deployment, state-of-the-art performance or external users.

The base model is Apache-2.0. Preserve its upstream terms and the SciFact dataset's separate
noncommercial terms when using the bundled research artifacts; source-code MIT does not
relicense external data or checkpoints.
