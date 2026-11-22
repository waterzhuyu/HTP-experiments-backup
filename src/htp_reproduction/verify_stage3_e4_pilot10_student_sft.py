"""Verify the full paired E4 update stream and frozen production adapter."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import torch
from torch import nn

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import pin_owned_files, validate_adapter_config, validate_optimizer_layout
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_source import load_adapter_exact
from .stage3_e2_pilot10_route_sft import bind_base
from .stage3_e4_pilot10_semantic_loss import SemanticHeads
from . import stage3_e4_pilot10_student_inputs as aligned
from . import stage3_e4_pilot10_student_sft as train
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths
from .verify_stage3_e2_pilot10_route_sft import restore_model
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND = 'stage3_e4_pilot10_student_sft_terminal'


def training_journal(a, binding, d, r, e):
    path = a.run/'steps.jsonl'
    e.check(path,r['steps_sha256'])
    restored = {}
    checked = 0
    size = train.CONFIG['effective_batch']
    observations = dict(samples=0,answer_tokens=0,roads=0,weak_trips=0)
    with path.open() as handle:
        for epoch,order in enumerate(d.schedule,start=1):
            for offset in range(0,len(order),size):
                batch = order[offset:offset+size]
                row = json.loads(next(handle))
                event = d.ledger[checked]
                checked += 1
                digest = hashlib.sha256(batch.astype('<i8').tobytes()).hexdigest()
                weak = int(event[4]) if r['arm']=='distill_weak' else 0
                expect = dict(step=checked,epoch=epoch,offset=offset,rows_sha256=digest,samples=int(event[1]),
                              answer_tokens=int(event[2]),road_occurrences=int(event[5]),weak_trips=weak)
                aligned.require(row,expect)
                if not all(math.isfinite(x) for x in [row['loss'],row['gradient_norm'],*row['parts'].values()]):
                    raise ValueError('Nonfinite recorded physical update')
                observations['samples'] += expect['samples']
                observations['answer_tokens'] += expect['answer_tokens']
                observations['roads'] += expect['road_occurrences']
                observations['weak_trips'] += weak
                boundary = (offset+len(batch)==len(order))
                if boundary or checked%500==0:
                    name = f'epoch_{epoch:03d}' if boundary else f'update_{checked:06d}'
                    folder = a.run/'checkpoints'/name
                    meta = e.record(folder/'checkpoint.json')
                    progress = dict(global_step=checked,epoch=epoch,epoch_examples=offset+len(batch))
                    aligned.require(meta,dict(kind='stage2_sft_training_checkpoint',contract=binding,
                                              progress=progress,saved_base_weights=False))
                    aux = e.check(folder/'auxiliary.pt')
                    pin_owned_files(e,folder,{
                        'checkpoint.json':e.hashes[str(folder/'checkpoint.json')],
                        'state.pt':meta['state_sha256'],'auxiliary.pt':aux})
                    receipt = dict(path=str(folder),state_sha256=meta['state_sha256'],auxiliary_sha256=aux)
                    restored[name]=receipt
                    if boundary:
                        aligned.require(r['epochs'][epoch-1],dict(epoch=epoch,steps=checked,checkpoint=receipt,
                                                                   answer_tokens=d.record['epoch_target_tokens']))
        if next(handle,None) is not None or checked!=d.record['planned_updates'] or r['last_step']!=row:
            raise ValueError('Missing or excess E4 optimizer updates')
    if set(restored)!={p.name for p in (a.run/'checkpoints').iterdir()}:
        raise ValueError('Checkpoint inventory differs from the real schedule')
    final = restored[f'epoch_{len(d.schedule):03d}']
    if r['latest_checkpoint']!=final:
        raise ValueError('Final checkpoint does not match terminal adapter')
    return final,dict(steps=checked,checkpoints=len(restored),**observations)


def audit(a,e):
    r = aligned.checked(a.run/'run.json',a.run_sha256,e)
    aligned.require(r,dict(kind=train.KIND,status='completed',mode='full',output=str(a.run),
                           seed=SEED,policy=POLICY,variant='E3-c',data_fraction=.1,test_dispatch_allowed=False,
                           counts_for_formal_comparison=True,type_evaluation_allowed=False))
    if r['arm'] not in aligned.ARMS or r['city'] not in ('chengdu','porto'):
        raise ValueError('Known E4 full arm/city required')
    verify_code(r,e,sources=code_paths(train.__file__))
    features = owned(Path(r['features'])) if r['arm']!='baseline' else None
    # Use the production TRAIN reader, including released teacher/labels only for active arms.
    d = train.TrainData(SimpleNamespace(packet=owned(Path(r['packet'])),packet_sha256=r['packet_sha256'],
                                     features=features,features_sha256=r['features_sha256'],
                                     arm=r['arm'],mode='full'),e)
    if (d.record['city']!=r['city'] or r['loss_weights']!=aligned.LOSS_WEIGHTS[r['arm']]
            or r['optimizer_steps']!=d.record['planned_updates'] or len(r['epochs'])!=len(d.schedule)
            or r['weak_labels_opened']!=(r['arm']=='distill_weak')
            or r['teacher_features_opened']!=(r['arm']!='baseline') or bind_base(e)!=r['base_model_files_sha256']):
        raise ValueError('Student source, scope or common optimizer budget differs')
    binding = dict(packet_sha256=r['packet_sha256'],arm=r['arm'],features_sha256=r['features_sha256'],
                   loss_weights=r['loss_weights'],config=train.CONFIG,planned_updates=d.record['planned_updates'])
    final,checked = training_journal(a,binding,d,r,e)
    weights,tok,v = adapter_assets(a.run,r,e)
    if v!=d.vocab or tok.backend_tokenizer.to_str()!=d.tok.backend_tokenizer.to_str():
        raise ValueError('Export changed the E3-c tokenizer')
    model = restore_model(r,v)
    validate_adapter_config(model,a.run/'adapter')
    heads = SemanticHeads(r['arm'],model.get_base_model().config.hidden_size,d.classes)
    root = Path(final['path'])
    state = torch.load(root/'state.pt',map_location='cpu',weights_only=False)
    if (set(state['adapter'])!=set(weights) or
            any(not torch.equal(w,state['adapter'][k]) for k,w in weights.items())):
        raise ValueError('Final adapter is not identical to its second-epoch checkpoint')
    saved = torch.load(root/'auxiliary.pt',map_location='cpu',weights_only=True)
    for key,p in heads.state_dict().items():
        value = saved[key]
        if value.shape!=p.shape or value.dtype!=p.dtype or not torch.isfinite(value).all():
            raise ValueError('Invalid saved E4 auxiliary state')
    heads.load_state_dict(saved,strict=True)
    validate_optimizer_layout(state,nn.ModuleDict({'language_model':model,'semantic_heads':heads}),
                              total_steps=d.record['planned_updates'])
    del state
    model = load_adapter_exact(model,weights)
    ids = tok.encode('Route preview: ',add_special_tokens=False)+v['added_ids'][:3]
    seq = torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        probe = model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=True,return_dict=True)
    if (tuple(probe.logits.shape)!=(1,len(ids),len(tok)) or not torch.isfinite(probe.logits).all()
            or probe.past_key_values.get_seq_length()!=len(ids)):
        raise ValueError('Restored student failed CPU cached forward')
    return dict(city=r['city'],variant=r['variant'],arm=r['arm'],packet=r['packet'],
                packet_sha256=r['packet_sha256'],validated_schedule_sha256=r['validated_schedule_sha256'],
                training_audit=dict(checked,final_adapter_equals_epoch2=True,optimizer_layout_verified=True),
                synthetic_cache_probe=dict(input_tokens=len(ids),finite_logits=True),
                permissible_evaluation_tasks=list(aligned.TASKS),type_evaluation_allowed=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--run-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Terminal verification requires empty CUDA visibility')
    a.run,a.output=owned(a.run),owned(a.output)
    torch.set_num_threads(1)
    git=revision()
    code={p:sha256(ROOT/p) for p in code_paths(__file__)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as handle:
        handle.write('{}\n')
    e=Evidence()
    r=dict(kind=KIND,status='running',seed=SEED,gpu_hours=0,run=str(a.run),source_run_sha256=a.run_sha256,
           test_dispatch_allowed=False,git_revision=git,source_code_sha256=code,
           started_utc=datetime.now(timezone.utc).isoformat(),
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output,r)
    try:
        r.update(audit(a,e))
        e.recheck()
        if any(sha256(ROOT/name)!=h for name,h in code.items()):
            raise ValueError('Terminal verifier implementation changed')
        r.update(status='passed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(a.output,r)


if __name__=='__main__':
    main()
