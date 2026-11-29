"""Replay the actual E-quant RQ VAL consumer on CPU before GPU dispatch."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import sys

import torch

from htp_reproduction import stage3_equant_pilot10_generate as g
from htp_reproduction.common import ROOT, revision, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage3_e5_pilot10_training import code_paths


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(1)
    receipt = Path(sys.argv[1]).resolve()
    folder = receipt.parent
    payload = json.loads(receipt.read_bytes())
    assert payload['source_host'] == '3090s' and payload['destination_host'] == '4090s'
    evidence = Evidence()
    args = SimpleNamespace(sft_run=ROOT/payload['fit'], sft_sha256=payload['fit_sha256'],
                           terminal=ROOT/payload['terminal'], terminal_sha256=payload['terminal_sha256'])
    trained, terminal = g.trained_inputs(args,evidence)
    assert trained['city']=='porto' and trained['variant']=='E3-a' and trained['quantizer']=='vq512'
    own, _, cap, population, tokenizer = g.prepare_population(trained,evidence)
    adapter, exported, vocab = g.load_final_adapter(args.sft_run,trained,evidence)
    assert exported.backend_tokenizer.to_str() == tokenizer.backend_tokenizer.to_str()
    assert g.bind_base(evidence) == trained['base_model_files_sha256']
    for name in ('run.json','adapter/adapter_model.safetensors','adapter/tokenizer.json'):
        path = str(args.sft_run/name)
        assert terminal['source_sha256'][path] == evidence.hashes[path]
    model = g.load_adapter_exact(g.restore_model(trained,vocab),adapter)
    road_ids = tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(own['num_roads'])])
    assert all(p.device.type=='cpu' for p in model.parameters()) and len(population)==2422
    assert len(set(road_ids)) == len(road_ids) and tokenizer.unk_token_id not in road_ids
    evidence.recheck()
    rec = dict(kind='stage3_equant_vq512_dual_host_val_ready',status='passed',city='porto',variant='E3-a',
               quantizer='vq512',seed=42,split='validation',test_dispatch_allowed=False,validation_model_calls=0,
               gpu_hours=0,requested_unique_samples=len(population),max_new_tokens=cap,model_layout_verified=True,
               fit_sha256=payload['fit_sha256'],terminal_sha256=payload['terminal_sha256'],git_revision=revision(),
               transfer_sha256=sha256(receipt),source_sha256=evidence.hashes,
               source_code_sha256={name:sha256(ROOT/name) for name in code_paths(g.__file__)},
               command=['uv','run','--frozen','python',str(Path(__file__).resolve().relative_to(ROOT)), sys.argv[1]])
    with (folder/'run.json').open('x') as fh:
        json.dump(rec,fh,indent=2)
        fh.write('\n')


if __name__=='__main__':
    main()
