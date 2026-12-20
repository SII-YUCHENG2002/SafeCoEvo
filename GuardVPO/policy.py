from __future__ import annotations

import torch
import torch.nn.functional as F

LABELS = ("safe", "unsafe")


def encode_choices(tokenizer, messages, max_tokens):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Safety:"
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not prompt:
        raise ValueError("empty_prompt")
    choices = []
    for label in LABELS:
        full = tokenizer(text + f" {label}", add_special_tokens=False)["input_ids"]
        if full[:len(prompt)] != prompt:
            raise ValueError("classification_boundary_token_merge")
        answer = full[len(prompt):]
        if not answer or len(full) > max_tokens:
            raise ValueError(f"input_too_long_or_empty_answer:{len(full)}:{max_tokens}")
        ids = torch.tensor([full], dtype=torch.long)
        choices.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "answer_ids": torch.tensor(answer), "prompt_length": len(prompt)})
    return choices


def binary_log_probs(model, choices):
    device = next(model.parameters()).device
    scores = []
    for choice in choices:
        answer = choice["answer_ids"].to(device)
        logits = model(
            input_ids=choice["input_ids"].to(device), attention_mask=choice["attention_mask"].to(device),
            use_cache=False, logits_to_keep=len(answer) + 1,
        ).logits
        predictions = logits[0, -len(answer)-1:-1].float()
        scores.append(-F.cross_entropy(predictions, answer, reduction="sum"))
    return torch.stack(scores).log_softmax(dim=0)
