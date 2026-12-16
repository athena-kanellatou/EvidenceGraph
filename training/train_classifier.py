"""Fine-tune a pretrained encoder and compare it to a TF-IDF logistic baseline."""

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from agent.state import LABELS
from agent.tools import load_jsonl, sha256, write_json
from evaluation.metrics import classification_metrics


def probability_predictions(probs):
    return [{"label": LABELS[int(np.argmax(p))], "probabilities": list(map(float, p))} for p in probs]


def encode(rows, tokenizer, max_length):
    dataset = Dataset.from_list(rows)
    return dataset.map(
        lambda x: {
            **tokenizer(x["claim"], x["evidence"], truncation="only_second", max_length=max_length),
            "labels": [LABELS.index(label) for label in x["label"]],
        },
        batched=True,
        remove_columns=dataset.column_names,
    )


def assert_disjoint(*splits):
    keys = [{r["claim_key"] for r in split} for split in splits]
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            if left & right:
                raise ValueError("Exact normalized claim leakage between splits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--model", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--out", default="models/classifier")
    parser.add_argument("--results", default="evaluation/results/classifier.json")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    data = Path(args.data)
    train, val, test = [load_jsonl(data / f"{name}.jsonl") for name in ["train", "validation", "test"]]
    assert_disjoint(train, val, test)
    if {r["label"] for r in train} != set(LABELS):
        raise ValueError("Training data must include all three classes")
    started = time.monotonic()
    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=30000),
        LogisticRegression(max_iter=1000, random_state=args.seed, class_weight="balanced"),
    )
    text = lambda rows: [r["claim"] + " [SEP] " + r["evidence"] for r in rows]
    baseline.fit(text(train), [r["label"] for r in train])
    raw = baseline.predict_proba(text(test))
    order = [list(baseline.classes_).index(label) for label in LABELS]
    baseline_metrics = classification_metrics(
        [r["label"] for r in test], probability_predictions(raw[:, order])
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, out / "tfidf.joblib")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=args.revision,
        num_labels=3,
        id2label=dict(enumerate(LABELS)),
        label2id={v: i for i, v in enumerate(LABELS)},
    )
    encoded = [encode(rows, tokenizer, args.max_length) for rows in [train, val, test]]
    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        seed=args.seed,
        data_seed=args.seed,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),
        logging_steps=25,
    )

    def metrics(eval_prediction):
        logits, gold = eval_prediction
        from sklearn.metrics import f1_score

        return {
            "macro_f1": f1_score(gold, logits.argmax(-1), labels=[0, 1, 2], average="macro", zero_division=0)
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded[0],
        eval_dataset=encoded[1],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
    )
    # Randomly initialized classification head is a sanity baseline, NOT a zero-shot model.
    before = trainer.predict(encoded[2])
    pre_probs = torch.as_tensor(before.predictions).softmax(-1).numpy()
    trainer.train()
    trainer.save_model(str(out))
    tokenizer.save_pretrained(out)
    after = trainer.predict(encoded[2])
    post_probs = torch.as_tensor(after.predictions).softmax(-1).numpy()
    gold = [r["label"] for r in test]
    predictions = probability_predictions(post_probs)
    write_json(
        args.results,
        {
            "status": "measured",
            "task": "claim + gold candidate abstract classification",
            "not_measured": [
                "end-to-end retrieval accuracy",
                "LLM provider comparisons",
                "clinical validity",
            ],
            "config": vars(args),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "model_commit": getattr(model.config, "_commit_hash", None),
            "hardware": "cuda" if torch.cuda.is_available() else "cpu",
            "seconds": time.monotonic() - started,
            "dataset_hashes": {
                name: sha256(data / f"{name}.jsonl") for name in ["train", "validation", "test"]
            },
            "tfidf_logistic": baseline_metrics,
            "pretrained_encoder_random_head_sanity_only": classification_metrics(
                gold, probability_predictions(pre_probs)
            ),
            "fine_tuned_encoder": classification_metrics(gold, predictions),
            "trainer_log": trainer.state.log_history,
        },
    )
    write_json(
        Path(args.results).with_name("test_predictions.json"),
        [{"id": r["id"], "gold": r["label"], **p} for r, p in zip(test, predictions)],
    )
    print(
        json.dumps(
            {"results": args.results, "macro_f1": classification_metrics(gold, predictions)["macro_f1"]}
        )
    )


if __name__ == "__main__":
    main()
