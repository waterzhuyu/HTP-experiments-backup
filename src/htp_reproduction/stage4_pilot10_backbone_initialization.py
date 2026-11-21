"""Matched H4 Qwen3 builds that differ only in the original frozen backbone."""

import hashlib
import json

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, set_seed

from .stage2_sft_core import attach_adapters

SCHEMES = ('random', 'pretrained')
BASE_SEED = 42
ADAPTER_SEED = 42
ADDED_ROW_SEED = 43


def recipe(scheme):
    if scheme not in SCHEMES:
        raise ValueError('Select the random or pretrained Qwen3 backbone')
    return dict(scheme=scheme, base_seed=BASE_SEED, adapter_seed=ADAPTER_SEED, added_row_seed=ADDED_ROW_SEED,
                added_rows='Independent FP32 normal with Qwen initializer_range, shared across both arms',
                frozen_layout='Qwen3-1.7B, tied word embeddings, BF16, same LoRA and new rows trainable',
                torch=str(torch.__version__), transformers=transformers.__version__)


def parameter_sha256(model):
    """Hash named CPU parameter values in deterministic parameter order."""
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        x = value.detach().contiguous()
        if x.device.type != 'cpu':
            raise ValueError('A frozen initialization fingerprint must come from CPU')
        h.update(json.dumps((name, list(x.shape), str(x.dtype))).encode() + b'\n')
        h.update(memoryview(x.view(torch.uint8).numpy()).cast('B'))
    return h.hexdigest()


def trainable_layout(model):
    return {name: dict(shape=list(value.shape), dtype=str(value.dtype), numel=value.numel())
            for name, value in model.named_parameters() if value.requires_grad}


def build(base_path, vocabulary, device, init):
    if init != recipe(init.get('scheme')):
        raise ValueError('The recorded CPU initialization implementation differs')
    cfg = AutoConfig.from_pretrained(base_path, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != 'qwen3' or not cfg.tie_word_embeddings:
        raise ValueError('Same tied Qwen3 configuration required in both H4 arms')
    set_seed(BASE_SEED)
    config = dict(config=cfg, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    if init['scheme'] == 'pretrained':
        base = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True, trust_remote_code=False,
                                                    **config)
    else:
        base = AutoModelForCausalLM.from_config(**config)
    if any(p.device.type != 'cpu' for p in base.parameters()):
        raise ValueError('Both backbone initializations must be built and certified on CPU')
    base.config.use_cache = False
    original_vocab = base.config.vocab_size
    base.resize_token_embeddings(vocabulary['vocabulary_size'], mean_resizing=False)
    digest = parameter_sha256(base)

    set_seed(ADAPTER_SEED)
    model = attach_adapters(base, vocabulary['added_ids'])
    added = model.get_input_embeddings().token_adapter.trainable_tokens_delta['default']
    if added is not model.get_output_embeddings().token_adapter.trainable_tokens_delta['default']:
        raise ValueError('New input and output token rows must use the same trainable parameter')
    generator = torch.Generator(device='cpu').manual_seed(ADDED_ROW_SEED)
    with torch.no_grad():
        added.normal_(mean=0., std=cfg.initializer_range, generator=generator)
    meta = dict(original_model_vocabulary=original_vocab, actual_vocabulary=base.config.vocab_size,
                frozen_base_sha256=digest, trainable_parameters=trainable_layout(model))
    return model.to(device), meta
