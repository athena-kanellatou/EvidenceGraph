"""Fixed-checkpoint causal-LM scoring with strict, inspectable output choices.

This is constrained decision scoring, not unrestricted JSON generation. Each call consumes
one causal-LM forward and one logical sampled/selected output token. All choice probabilities,
payloads, tokens, timings and seeds are recorded. There are no hidden reasoning completions.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

PROMPTS = Path(__file__).parent / "prompts"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def role_seed(seed, role):
    return int(hashlib.sha256(f"{seed}:{role}".encode()).hexdigest()[:8], 16)


class LocalChoiceModel:
    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(config.get("threads", 4))
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
        self.model = AutoModelForCausalLM.from_pretrained(
            config["model"], revision=config["revision"], dtype=getattr(torch, config.get("dtype", "float32"))
        ).eval()
        self.identity = {
            "model": config["model"],
            "revision": getattr(self.model.config, "_commit_hash", None),
            "backend": "local_causal_lm_choice_scoring",
            "torch": torch.__version__,
            "dtype": str(self.model.dtype),
        }

    def choose(self, task, payload, choices, ledger, seed):
        started = time.perf_counter()
        instruction = (PROMPTS / f"{task}.txt").read_text()
        mapping_seed = int(digest(payload["claim"])[:8], 16)
        order = np.random.default_rng(mapping_seed).permutation(len(choices)).tolist()
        options = {LETTERS[i]: choices[j] for i, j in enumerate(order)}
        message = instruction + "\nOptions: " + canonical(options) + "\nRecords: " + canonical(payload)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
        )
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        n_input = encoded["input_ids"].shape[1]
        if n_input > self.config["max_input_tokens"]:
            from study.resources import BudgetExceeded

            raise BudgetExceeded(f"context ceiling ({n_input}); no silent truncation")
        ledger.reserve(n_input)
        token_ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in options]
        if any(len(ids) != 1 for ids in token_ids):
            raise ValueError("Every decision option must be one token")
        with self.torch.inference_mode():
            logits = self.model(**encoded, logits_to_keep=1, use_cache=False).logits[
                0, -1, [ids[0] for ids in token_ids]
            ]
            temperature = self.config["temperature"]
            letter_probabilities = (logits.float() / max(temperature, 1e-8)).softmax(-1).tolist()
            probabilities = [0.0] * len(choices)
            for i, original_index in enumerate(order):
                probabilities[original_index] = letter_probabilities[i]
        # Monitor uses risk probability itself; decisions sample to measure repeated-run variability.
        rng = np.random.default_rng(seed)
        index = (
            int(np.argmax(probabilities))
            if task == "monitor" or temperature == 0
            else int(rng.choice(len(choices), p=np.asarray(probabilities) / sum(probabilities)))
        )
        record = {
            "task": task,
            "payload": payload,
            "choices": choices,
            "selected_index": index,
            "probabilities": probabilities,
            "input_tokens": n_input,
            "output_tokens": 1,
            "seconds": time.perf_counter() - started,
            "seed": seed,
            "option_order": order,
            "prompt_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "prompt_tokens_sha256": hashlib.sha256(encoded["input_ids"].numpy().tobytes()).hexdigest(),
        }
        ledger.add(record)
        return choices[index], probabilities


class ScriptedModel:
    """CI-only deterministic contract backend. Never presented as an AI experiment."""

    identity: ClassVar[dict] = {"backend": "scripted_contract_test", "model": "none", "revision": "none"}

    def choose(self, task, payload, choices, ledger, seed):
        n = len(canonical(payload).encode())  # intentionally conservative byte count, not tokenizer tokens
        ledger.reserve(n)
        if task == "monitor":
            index = 0
        else:
            index = int(seed) % len(choices)
        probs = [0.1 / max(1, len(choices) - 1)] * len(choices)
        probs[index] = 0.9
        ledger.add(
            {
                "task": task,
                "payload": payload,
                "choices": choices,
                "selected_index": index,
                "probabilities": probs,
                "input_tokens": n,
                "output_tokens": 1,
                "seconds": 0.0,
                "seed": seed,
                "prompt_sha256": "scripted",
                "token_count_note": "bytes, contract backend only",
            }
        )
        return choices[index], probs
