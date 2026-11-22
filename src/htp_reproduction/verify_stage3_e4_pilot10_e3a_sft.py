"""Reconstruct a full E3-a E4 student and audit its four-task training stream."""

import argparse
from datetime import datetime, timezone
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
from .stage2_pilot10_sft_source import validate_adapter_config, validate_optimizer_layout
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_core import CONFIG
from .stage2_sft_source import load_adapter_exact
from .stage3_e2_pilot10_route_sft import bind_base
from .stage3_e4_pilot10_e3a_packet import TASKS, VARIANT
from . import stage3_e4_pilot10_e3a_sft as train
from .stage3_e4_pilot10_semantic_loss import SemanticHeads
from .stage3_e4_pilot10_student_inputs import ARMS, LOSS_WEIGHTS, checked, require
from .stage3_e4_start_pilot10_data import SEED, TZ
from .stage3_e5_pilot10_training import code_paths
from .verify_stage3_e2_pilot10_route_sft import restore_model
from .verify_stage3_e4_pilot10_student_sft import training_journal
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND = 'stage3_e4_pilot10_e3a_student_sft_terminal'


def audit(a,e):
    r = checked(a.run/'run.json',a.run_sha256,e)
    require(r,dict(kind=train.KIND,status='completed',mode='full',output=str(a.run),seed=SEED,
                   policy=POLICY,variant=VARIANT,data_fraction=.1,test_dispatch_allowed=False,
                   type_evaluation_allowed=False,counts_for_formal_comparison=True,training_config=CONFIG))
    arm = r['arm']
    if arm not in ARMS or r['city'] not in TZ:
        raise ValueError('Known E4 arm and city required')
    verify_code(r,e,sources=code_paths(train.__file__))
    features = owned(Path(r['features'])) if arm != 'baseline' else None
    args = SimpleNamespace(packet=owned(Path(r['packet'])),packet_sha256=r['packet_sha256'],
                           features=features,features_sha256=r['features_sha256'],arm=arm,mode='full')
    d = train.E3aTrainData(args,e)
    expected = dict(city=d.record['city'],loss_weights=LOSS_WEIGHTS[arm],
                    optimizer_steps=d.record['planned_updates'],planned_updates=d.record['planned_updates'],
                    planned_epochs=len(d.schedule),vocabulary_size=len(d.tok),
                    shared_task_budget=d.record['training_packets'],
                    validated_schedule_sha256=d.record['output_sha256']['schedule.npy'],
                    weak_labels_opened=arm=='distill_weak',teacher_features_opened=arm!='baseline',
                    base_model_files_sha256=bind_base(e))
    require(r,expected)
    if len(r['epochs']) != len(d.schedule):
        raise ValueError('Recorded optimizer epoch count differs')
    binding = dict(packet_sha256=r['packet_sha256'],arm=arm,features_sha256=r['features_sha256'],
                   loss_weights=r['loss_weights'],config=CONFIG,planned_updates=d.record['planned_updates'])
    final,journal = training_journal(a,binding,d,r,e)
    weights,tok,vocab = adapter_assets(a.run,r,e)
    if vocab != d.vocab or tok.backend_tokenizer.to_str() != d.tok.backend_tokenizer.to_str():
        raise ValueError('Exported E3-a tokenizer changed')
    model = restore_model(r,vocab)
    validate_adapter_config(model,a.run/'adapter')
    heads = SemanticHeads(arm,model.get_base_model().config.hidden_size,d.classes)
    history = Path(final['path'])
    state = torch.load(history/'state.pt',map_location='cpu',weights_only=False)
    if set(state['adapter']) != set(weights) or any(not torch.equal(w,state['adapter'][k]) for k,w in weights.items()):
        raise ValueError('Final adapter differs from its second-epoch checkpoint')
    saved = torch.load(history/'auxiliary.pt',map_location='cpu',weights_only=True)
    for key,parameter in heads.state_dict().items():
        value = saved[key]
        if value.shape != parameter.shape or value.dtype != parameter.dtype or not torch.isfinite(value).all():
            raise ValueError('Invalid final auxiliary tensor')
    heads.load_state_dict(saved,strict=True)
    validate_optimizer_layout(state,nn.ModuleDict({'language_model':model,'semantic_heads':heads}),
                              total_steps=d.record['planned_updates'])
    del state
    model = load_adapter_exact(model,weights)
    ids = tok.encode('Route preview: ',add_special_tokens=False)+vocab['added_ids'][:3]
    seq = torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        probe = model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=True,return_dict=True)
    if (tuple(probe.logits.shape) != (1,len(ids),len(tok)) or not torch.isfinite(probe.logits).all()
            or probe.past_key_values.get_seq_length() != len(ids)):
        raise ValueError('Restored E3-a student failed cached CPU forward')
    return dict(city=r['city'],variant=VARIANT,arm=arm,packet=r['packet'],packet_sha256=r['packet_sha256'],
                validated_schedule_sha256=r['validated_schedule_sha256'],
                training_audit=dict(journal,final_adapter_equals_epoch2=True,optimizer_layout_verified=True),
                synthetic_cache_probe=dict(input_tokens=len(ids),finite_logits=True),
                permissible_evaluation_tasks=list(TASKS),type_evaluation_allowed=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--run-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Terminal verification requires empty CUDA visibility')
    a.run,a.output = owned(a.run),owned(a.output)
    torch.set_num_threads(1)
    git=revision()
    hashes={name:sha256(ROOT/name) for name in code_paths(__file__)}
    with a.output.open('x') as f:
        f.write('{}\n')
    e=Evidence()
    r=dict(kind=KIND,status='running',seed=SEED,test_dispatch_allowed=False,gpu_hours=0,git_revision=git,
           source_code_sha256=hashes,run=str(a.run),source_run_sha256=a.run_sha256,
           command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
           started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output,r)
    try:
        r.update(audit(a,e))
        e.recheck()
        if any(sha256(ROOT/name) != digest for name,digest in hashes.items()):
            raise ValueError('Terminal verification source changed')
        r.update(status='passed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(a.output,r)


if __name__ == '__main__':
    main()
