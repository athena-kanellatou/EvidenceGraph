"""Plot measured held-out confusion matrices using a shared count scale."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    result = json.loads(Path("evaluation/results/classifier.json").read_text())
    keys = ["tfidf_logistic", "fine_tuned_encoder"]
    maximum = max(np.asarray(result[k]["confusion_matrix"]).max() for k in keys)
    labels = ["Supported", "Contradicted", "Insufficient"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, key, title in zip(axes, keys, ["TF-IDF + logistic regression", "Fine-tuned compact BERT"]):
        counts = np.asarray(result[key]["confusion_matrix"])
        heatmap = ax.imshow(counts, cmap="Blues", vmin=0, vmax=maximum)
        ax.set_xticks(range(3), labels, rotation=25, ha="right")
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Gold label")
        ax.set_title(f"{title}\nMacro-F1: {result[key]['macro_f1']:.3f}")
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    str(counts[i, j]),
                    ha="center",
                    va="center",
                    color="white" if counts[i, j] > maximum * 0.6 else "black",
                )
    fig.colorbar(heatmap, ax=axes, label="Examples", shrink=0.8)
    fig.suptitle("SciFact candidate-abstract classification | 337 held-out pairs")
    fig.savefig("evaluation/results/confusion_matrices.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
