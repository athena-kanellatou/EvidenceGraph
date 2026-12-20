# Interpretation of the exploratory CPU results

The experiment does **not** establish that delegation reduces scientific-verification reliability,
or that workflow monitoring fixes it. Its useful result is a reproducible negative/uncertain
finding with explicit failure and coverage accounting.

The team scored 0.247 macro-F1 versus 0.272 for the single agent. The paired difference was
-0.025, with a 95% claim-bootstrap interval of [-0.098, 0.046]. This is compatible with worsening,
no difference, or improvement. The very low absolute performance of the 135M model limits what
can be learned about stronger agent systems from the architecture comparison.

The final-answer monitor detected 3 of 68 naturally incorrect proposals; the workflow monitor
detected 4 of 68. Their natural-label false-alarm counts were 1/22 and 2/22 respectively. After
repair and rechecking, C accepted 86/90 answers and D accepted 84/90. Incorrect accepted answers
numbered 65 and 64: reducing accepted error by one answer also reduced coverage. Error among
accepted answers stayed about 76% in both arms. More visibility therefore did not demonstrate
a useful reliability fix here. Flags on correct labels may still reflect genuine workflow
concerns; independent annotation is needed before calling those blocks unnecessary.

Constructed failures tell a different, narrower story. Both arms detected every quotation
mismatch because they shared an exact citation gate. C detected 56.25% of injected failures at
37.5% false alarms, while D detected 50% at 12.5% false alarms. **These achieved evaluation
false-alarm rates differ**, despite calibration to at most 10% on development controls. The
sensitivity figures cannot be read as a same-evaluation-FPR superiority comparison. Calibration
did not transfer reliably across the small constructed cohort split, particularly for C.
Constructed detection does not validate natural-error detection.

Several limits prevent a broader conclusion: only 30 claims and 12 constructed base cohorts,
one small model, constrained next-token decisions rather than free-form deliberation,
harness-attached quotations, reused SciFact data, and no completed independent workflow ratings.
Additional context also adds prompt length, so visibility is not isolated from context-length
effects. The claim-level and source-group intervals, raw trajectories, and audit accompany the
report rather than being replaced by a single headline score.

The next substantive work is to complete the blinded human review, check disagreement cases,
and test a more capable checkpoint under a new prospective protocol before expanding the
sample. The existing runner supports larger runs; a larger reused sample would still be
exploratory. No biological misuse or biosecurity safeguard effectiveness was measured.
