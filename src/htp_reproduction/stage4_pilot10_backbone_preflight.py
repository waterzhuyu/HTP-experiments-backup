"""Verify full-size H4 random and pretrained backbone initialization on CPU."""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import os
from pathlib import Path
import sys
import traceback

from safetensors.torch import save
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_pilot10_model_source import owned
from .stage2_sft_core import adapter_state
from . import stage4_pilot10_backbone_initialization as backbone
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_sft_run import BASE_MODEL, vocab_and_base
from .stage4_pilot10_train_stream import JointTrainPacket

KIND = 'stage4_pilot10_backbone_initialization_preflight'


def probe(scheme, tokenizer, vocabulary):
    init = backbone.recipe(scheme)
    model, layout = backbone.build(BASE_MODEL, vocabulary, torch.device('cpu'), init)
    adapters = adapter_state(model)
    adapter_hashes = {name: hashlib.sha256(save({'parameter': value})).hexdigest()
                      for name, value in adapters.items()}
    del adapters
    model.eval().requires_grad_(False)
    token_ids = tokenizer.encode('Trajectory:', add_special_tokens=False)
    token_ids += tokenizer.convert_tokens_to_ids(['<road_0>', '<a_0>', '<b_0>', '<dur_0>'])
    ids = torch.tensor([token_ids])
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
    shape = list(result.logits.shape)
    if shape != [1, len(token_ids), len(tokenizer)] or not torch.isfinite(result.logits).all() or result.past_key_values is None:
        raise ValueError('Frozen Qwen initialization must run a finite forward pass with cache')
    frozen_parameters = sum(p.numel() for p in model.parameters())
    logits_hash = hashlib.sha256(save({'logits': result.logits.contiguous()})).hexdigest()
    return dict(recipe=init, model=layout, total_parameters=frozen_parameters, adapter_sha256=adapter_hashes,
                probe_tokens=len(token_ids), probe_logits_shape=shape, probe_logits_sha256=logits_hash)


def execute(args, r):
    packet = JointTrainPacket(args.packet, args.packet_sha256)
    tokenizer, vocabulary, base_files = vocab_and_base(packet)
    r.update(city=packet.record['city'], variant=packet.record['variant'], base_model_sha256=base_files)
    measurements = {}
    for scheme in backbone.SCHEMES:
        measurements[scheme] = probe(scheme, tokenizer, vocabulary)
        r['arms'] = measurements
        dump_json(args.output / 'run.json', r)
        gc.collect()
    random, pretrained = (measurements[scheme] for scheme in backbone.SCHEMES)
    common = ('total_parameters', 'adapter_sha256', 'probe_tokens', 'probe_logits_shape')
    if (any(random[key] != pretrained[key] for key in common)
            or random['model']['trainable_parameters'] != pretrained['model']['trainable_parameters']
            or random['model']['frozen_base_sha256'] == pretrained['model']['frozen_base_sha256']
            or random['probe_logits_sha256'] == pretrained['probe_logits_sha256']):
        raise ValueError('Must share the exact trainable initialization and differ in the frozen backbone')
    repeat = probe('random', tokenizer, vocabulary)
    if repeat != random:
        raise ValueError('Rebuilding a random backbone must reproduce its weights and probe logits exactly')
    packet.evidence.recheck()
    r.update(random_reconstruction_bitwise_identical=True, initial_adapter_bitwise_identical=True,
             source_sha256=packet.evidence.hashes.copy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--packet-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('The initialization audit is CPU only')
    torch.set_num_threads(1)
    args.packet, args.output = owned(args.packet), owned(args.output)
    code = {name: sha256(ROOT / name) for name in code_paths(__file__)}
    r = dict(kind=KIND, status='running', seed=42, gpu_hours=0, test_dispatch_allowed=False,
             optimizer_steps=0, validation_rows_read=0, git_revision=revision(), source_code_sha256=code,
             packet=str(args.packet), packet_sha256=args.packet_sha256, arms={},
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    args.output.mkdir(parents=True, exist_ok=False)
    dump_json(args.output / 'run.json', r)
    try:
        execute(args, r)
        if any(sha256(ROOT / key) != digest for key, digest in code.items()):
            raise ValueError('Backbone preflight source changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output / 'run.json', r)


if __name__ == '__main__':
    main()
