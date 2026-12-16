"""Optional locally trained LoRA extractor, with strict JSON output validation."""

import json

from agent.state import Extraction


def extraction_prompt(claim, source_id, text):
    return (
        "Extract evidence for this claim as JSON {passages: [...]}. Use exact character offsets. "
        + json.dumps({"claim": claim, "source_id": source_id, "text": text})
    )


class LoraExtractor:
    def __init__(self, checkpoint, max_new_tokens=1024):
        import torch
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.model = AutoPeftModelForCausalLM.from_pretrained(checkpoint).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def __call__(self, claim, sources):
        passages = []
        for source in sources:
            messages = [
                {"role": "user", "content": extraction_prompt(claim, source["source_id"], source["text"])}
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = self.tokenizer(prompt, return_tensors="pt")
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            text = self.tokenizer.decode(
                generated[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True
            )
            extraction = Extraction.model_validate_json(text)
            passages.extend([p.model_dump() for p in extraction.passages])
        return Extraction(passages=passages)
