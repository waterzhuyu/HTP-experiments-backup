"""Rebuild a frozen base and reload the exact saved LoRA/new-token adapter."""
from pathlib import Path
import torch
from peft import PeftModel
from .common import sha256
from .language_initialization import build_base
from .language_model import resize_and_initialize


def load_saved_adapter(run, vocabulary, adapter_path, expected_adapter_sha, device='cuda'):
    adapter_path=Path(adapter_path)
    if sha256(adapter_path/'adapter_model.safetensors')!=expected_adapter_sha:
        raise ValueError('Adapter checkpoint changed')
    model,info=build_base(run)
    expected=run.get('base_initialization_info')
    if expected is not None and info!=expected:
        raise ValueError('Base reconstruction fingerprint differs')
    ids=sorted(vocabulary['ids'].values())
    observed=resize_and_initialize(model,vocabulary['expanded_vocab'],ids)
    for k,v in observed.items():
        if vocabulary[k]!=v:raise ValueError(f'Vocabulary contract differs: {k}')
    # Saved trainable-token rows replace their initialization, including projection.
    model=PeftModel.from_pretrained(model,adapter_path,is_trainable=False).to(device).eval()
    model.requires_grad_(False)
    return model,info
