"""Load the frozen Guard base model and trainable LoRA adapter."""

from __future__ import annotations

import torch


def load_model(config, *, adapter=None, local_rank=0, training=True):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        config["guard_model_path"], dtype=torch.bfloat16, device_map={"": local_rank},
        local_files_only=True, trust_remote_code=True,
    )
    base.config.use_cache = False
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=training)
    elif training:
        model = get_peft_model(base, LoraConfig(
            r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules=config["target_modules"],
        ))
    else:
        model = base
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "attention_dropout") and isinstance(module.attention_dropout, (int, float)):
            module.attention_dropout = 0.0
    if training:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.eval()
    return model


def resolve_input_limit(config, override=None):
    from transformers import AutoConfig

    raw = AutoConfig.from_pretrained(config["guard_model_path"], local_files_only=True, trust_remote_code=True)
    capacity = getattr(getattr(raw, "text_config", raw), "max_position_embeddings", None)
    requested = int(config["max_input_tokens"] if override is None else override)
    if capacity is None or not 0 < requested <= capacity:
        raise ValueError(f"input_limit_outside_model_capacity:{requested}:{capacity}")
    return requested


def tokenizer_and_limit(config, override=None):
    from transformers import AutoTokenizer

    requested = resolve_input_limit(config, override)
    tokenizer = AutoTokenizer.from_pretrained(config["guard_model_path"], local_files_only=True, trust_remote_code=True)
    return tokenizer, requested
