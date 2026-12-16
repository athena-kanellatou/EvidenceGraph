"""Optional causal-LM LoRA for exact evidence extraction. Not part of default demo."""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from agent.extractors import extraction_prompt
from agent.tools import load_jsonl, sha256, write_json


def extraction_examples(rows):
    examples = []
    for row in rows:
        # SciFact's independently annotated rationale sentences become exact extraction targets.
        passages = row["gold_spans"]
        prompt = extraction_prompt(row["claim"], row["source_id"], row["evidence"])
        examples.append(
            {
                "prompt": [{"role": "user", "content": prompt}],
                "completion": [{"role": "assistant", "content": json.dumps({"passages": passages})}],
            }
        )
    return Dataset.from_list(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="models/extractor-lora")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-validation", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    data = Path(args.data)
    train, val = [extraction_examples(load_jsonl(data / f"{s}.jsonl")) for s in ["train", "validation"]]
    if args.limit_train:
        train = train.select(range(min(len(train), args.limit_train)))
    if args.limit_validation:
        val = val.select(range(min(len(val), args.limit_validation)))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        seed=args.seed,
        learning_rate=2e-4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_length=2048,
        completion_only_loss=True,
        eval_strategy="epoch",
        report_to="none",
        bf16=False,
        fp16=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    write_json(
        Path(args.out) / "run_manifest.json",
        {
            "config": vars(args),
            "task": "annotated rationale extraction",
            "data_hashes": {s: sha256(data / f"{s}.jsonl") for s in ["train", "validation"]},
            "status": "trained; extraction quality requires held-out evaluation",
            "actual_examples": {"train": len(train), "validation": len(val)},
            "logs": trainer.state.log_history,
        },
    )


if __name__ == "__main__":
    main()
