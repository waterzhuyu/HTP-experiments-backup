"""Independently verify the complete Porto E3-a POI adapter and TRAIN journal."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import validate_adapter_config, validate_optimizer_layout, verify_pilot10_step_stream
from .stage2_sft_source import load_adapter_exact
from . import stage3_e_poi_pilot10_e3a_pairs as pairs
from . import stage3_e_poi_pilot10_e3a_sft as train
from .stage3_e_poi_pilot10_pairs import bound_read, utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_style_pilot10_sft import CONTRACT
from .verify_stage3_e2_pilot10_route_sft import check_checkpoints, restore_model
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND = 'stage3_porto_e_poi_pilot10_e3a_sft_terminal'


def trained_run(folder,digest,e):
    r=bound_read(folder/'run.json',digest,e)
    pairs.require(r,dict(kind=train.KIND,status='completed',mode='full',output=str(folder),city=pairs.CITY,
                  variant=pairs.VARIANT,seed=pairs.SEED,population_policy=POLICY,data_fraction=.1,
                  test_dispatch_allowed=False,completed_epochs=2,all_selected_training_completed=True,
                  engineering_only=False,sdpa_backend='math'))
    if r['task'] not in pairs.TASKS or r['arm'] not in pairs.ARMS or r['optimizer_steps']!=r['budget']['total_updates']:
        raise ValueError('Exact completed two-epoch E3-a Porto POI arm required')
    verify_code(r,e,paths=code_paths(train.__file__))
    return r


def verify(a,e):
    r=trained_run(a.sft_run,a.sft_sha256,e)
    args=SimpleNamespace(corpus=owned(r['corpus']),corpus_sha256=r['corpus_sha256'],
                         verification=owned(r['verification']),verification_sha256=r['verification_sha256'],
                         engineering_run=a.engineering_run,gpu=r['gpu'],task=r['task'],arm=r['arm'])
    fields=('city','variant','task','arm','sdpa_backend','corpus_sha256','verification_sha256','host')
    expected={k:r[k] for k in fields}
    (dataset,tokenizer,vocab),_=train.inputs(args,e,expected)
    if any(expected[k]!=r[k] for k in (*CONTRACT,'eligible_train_ids_sha256','complete_epoch_samplers')):
        raise ValueError('Final adapter uses different matched training inputs')
    train.require_engineering(args,e,expected)
    if expected['engineering_run_sha256']!=r['engineering_run_sha256']:
        raise ValueError('Final training used a different engineering replay')
    weights,exported,exported_vocab=adapter_assets(a.sft_run,r,e)
    if (vocab!=exported_vocab or tokenizer.backend_tokenizer.to_str()!=exported.backend_tokenizer.to_str()
            or tokenizer.special_tokens_map!=exported.special_tokens_map):
        raise ValueError('Final adapter modified the paired vocabulary')
    stream=a.sft_run/'steps.jsonl'
    e.check(stream)
    with stream.open() as f:
        audit=verify_pilot10_step_stream(map(json.loads,f),dataset.canonical_ids,dataset.target_tokens,r['epochs'])
    if (audit['last_step']!=r['last_step'] or
            audit['supervised_tokens_per_epoch']!=r['training_token_accounting']['per_epoch_supervised_tokens']):
        raise ValueError('Actual optimizer journal differs from the fixed token count')
    state=check_checkpoints(a.sft_run,r,audit,e,weights,binding={k:r[k] for k in CONTRACT})
    model=restore_model(r,vocab)
    validate_adapter_config(model,a.sft_run/'adapter')
    validate_optimizer_layout(state,model,total_steps=r['budget']['total_updates'])
    del state
    model=load_adapter_exact(model,weights)
    probe_tokens=tokenizer.encode('POI:',add_special_tokens=False)+vocab['poi_ids'][:3]
    probe=torch.tensor([probe_tokens],dtype=torch.long)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        out=model(input_ids=probe,attention_mask=torch.ones_like(probe),use_cache=True,return_dict=True)
    if (tuple(out.logits.shape)!=(1,len(probe_tokens),len(tokenizer)) or not torch.isfinite(out.logits).all()
            or out.past_key_values.get_seq_length()!=len(probe_tokens)):
        raise ValueError('Restored Qwen failed cached POI-token forward')
    audit['checkpoints_verified']=len(audit.pop('checkpoint_progress'))
    audit.update(optimizer_layout_verified=True,final_adapter_equals_epoch2=True,adapter_tensors=len(weights),
                 canonical_train_visits=2*len(dataset))
    return dict({k:r[k] for k in ('city','variant','task','arm','corpus','corpus_sha256','verification','verification_sha256')},
                training_audit=audit,synthetic_cache_probe=dict(finite_logits=True,input_tokens=len(probe_tokens)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('sft-run','engineering-run','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sft-sha256',required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Empty CUDA visibility required for the terminal reader')
    a.sft_run,a.engineering_run,a.output=map(owned,(a.sft_run,a.engineering_run,a.output))
    torch.set_num_threads(1)
    hashes={name:sha256(ROOT/name) for name in code_paths(__file__)}
    with a.output.open('x') as f:
        f.write('{}\n')
    e=Evidence()
    r=dict(kind=KIND,status='running',sft_run=str(a.sft_run),source_run_sha256=a.sft_sha256,seed=pairs.SEED,
           variant=pairs.VARIANT,test_dispatch_allowed=False,gpu_hours=0,git_revision=revision(),
           source_code_sha256=hashes,started_utc=utcnow(),
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output,r)
    try:
        r.update(verify(a,e))
        e.recheck()
        if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
            raise ValueError('Terminal verifier bytes changed')
        r.update(status='passed',source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=utcnow()
        dump_json(a.output,r)


if __name__=='__main__':
    main()
