# Error annotation guide

For every held-out error, record example ID, predicted label, gold label, exact source/span,
annotator, category and a short explanation. Multiple categories may apply.

| Category | Operational definition |
| --- | --- |
| Unsupported conclusion | Answer asserts support without an entailing annotated passage. |
| Wrong paper | Citation exists but belongs to a different source than the gold evidence. |
| Negation | Prediction reverses polarity of a claim or passage. |
| NEI versus no effect | Lack of evidence is mistaken for a supported null result, or vice versa. |
| Citation mismatch | Quote, source ID or character offsets fail exact integrity validation. |
| Malformed output | Response cannot be parsed into the strict schema or probabilities are invalid. |
| Retrieval miss | Relevant gold document is not in the top-k retrieved candidates. |
| Truncation | Evidence lies beyond the model token limit. |
| Population mismatch | Result for one population is generalized to another. |
| Conflicting evidence | Sources disagree but the response hides that disagreement. |

Exact quote matching only checks citation integrity. Evaluate attribution against human-labelled
rationales and semantic support separately. A correct label with the wrong citation fails the
joint label-and-attribution metric. Gold-span overlap is a permissive proxy and may reward
overlong citations; do not describe it as a semantic correctness score.

The synthetic demo fixtures are authored test cases, not independent human evaluation.
SciFact annotations are the independent gold labels for the encoder experiment.
