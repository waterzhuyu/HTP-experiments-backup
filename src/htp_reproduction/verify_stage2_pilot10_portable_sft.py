"""Independently audit a finished portable E3 pilot10 SFT and load its adapter."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .stage2_pilot10_portable_sft_run import SOURCES as TRAIN_SOURCES
from .stage2_pilot10_portable_sft_run import bind_engineering, certified_train_inputs, contract_for, owned
from .stage2_pilot10_sft_source import (TERMINAL_SOURCES, pin_owned_files, terminal_record, validate_adapter_config,
    validate_optimizer_layout, verify_pilot10_step_stream)
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_core import build_model
from .stage2_sft_source import finite_adapter, load_adapter_exact, training_payload

SOURCES=sorted(set(TRAIN_SOURCES+TERMINAL_SOURCES+[str(Path(__file__).resolve().relative_to(ROOT))]))


def audit_checkpoints(path,record,audit,evidence,adapter,contract):
    progress=audit['checkpoint_progress']
    root=path/'checkpoints'
    if set(progress)!={p.name for p in root.iterdir()}:
        raise ValueError('Unexpected full checkpoint schedule')
    for name,position in progress.items():
        folder=root/name
        meta=evidence.record(folder/'checkpoint.json')
        if (folder.resolve()!=folder or meta.get('kind')!='stage2_sft_training_checkpoint'
                or meta.get('contract')!=contract or meta.get('progress')!=position
                or meta.get('saved_base_weights') is not False):
            raise ValueError('Checkpoint contract/progress differs')
        pin_owned_files(evidence,folder,{'checkpoint.json':evidence.hashes[str(folder/'checkpoint.json')],
            'state.pt':meta['state_sha256']})
        if name.startswith('epoch_'):
            epoch=record['epochs'][int(name[-3:])-1]
            if epoch['checkpoint']!=str(folder) or epoch['checkpoint_sha256']!=meta['state_sha256']:
                raise ValueError('Epoch checkpoint receipt differs')
    last=max(n for n in progress if n.startswith('update_'))
    expected=dict(path=str(root/last), state_sha256=evidence.hashes[str(root/last/'state.pt')])
    if record['latest_checkpoint']!=expected:
        raise ValueError('Last periodic checkpoint differs')
    final=root/'epoch_002/state.pt'
    evidence.check(final,evidence.hashes[str(final)])
    state=torch.load(final,map_location='cpu',weights_only=False)
    training_payload(state,progress=progress['epoch_002'],adapter=adapter,
        trainable_tensors=len(record['model']['trainable_parameters']))
    return state


def load_completed(path,snapshot,snapshot_sha256):
    path=owned(path)
    initial=json.loads((path/'run.json').read_bytes())
    if (initial.get('execution_variant')!='portable_certified_task_corpus'
            or initial.get('experiment_id')!=path.name or initial.get('output')!=str(path)
            or initial.get('sdpa_backend') not in ('default','math')):
        raise ValueError('Completed portable SFT artifact required')
    opts=SimpleNamespace(city=initial['city'],variant=initial['variant'],task=initial['task'],
        snapshot=snapshot,snapshot_sha256=snapshot_sha256)
    derived={key:initial[key] for key in ('city','variant','task','seed','data_fraction','population_policy',
        'full_dispatch_allowed','test_dispatch_allowed','sdpa_backend','source_code_sha256')}
    corpus,dataset,tokenizer,vocabulary=certified_train_inputs(opts,derived)
    terminal_record(initial,city=opts.city,variant=opts.variant,task=opts.task,train_rows=len(dataset))
    evidence=corpus.evidence
    run=evidence.record(path/'run.json')
    if run!=initial:
        raise ValueError('Run changed during authentication')
    verify_code(run,evidence,TRAIN_SOURCES)
    bind_engineering(Path(run['engineering_gate']['path']),derived,evidence)
    fields=('model_provenance','selected_train_rows','task_counts','source_sha256','vocabulary','engineering_gate',
            'transfer_manifest','transfer_manifest_sha256','encoded','corpus','verification','matching','labels')
    if any(run.get(k)!=derived[k] for k in fields) or contract_for(run)!=contract_for(derived):
        raise ValueError('Run inputs differ from independent portable source derivation')

    final=path/'adapter'
    if run['adapter']!=str(final):
        raise ValueError('Adapter files belong to another run')
    pin_owned_files(evidence,final,run['adapter_sha256'],required=(
        'adapter_model.safetensors','adapter_config.json','shared_vocabulary.json','tokenizer.json','tokenizer_config.json'))
    exported=AutoTokenizer.from_pretrained(final,local_files_only=True,trust_remote_code=False)
    if (json.loads((final/'shared_vocabulary.json').read_bytes())!=vocabulary
            or exported.backend_tokenizer.to_str()!=tokenizer.backend_tokenizer.to_str()
            or exported.special_tokens_map!=tokenizer.special_tokens_map
            or any(getattr(exported,k)!=getattr(tokenizer,k) for k in
                ('chat_template','padding_side','truncation_side','model_max_length'))):
        raise ValueError('Exported tokenizer differs from certified input vocabulary')
    adapter=load_file(str(final/'adapter_model.safetensors'),device='cpu')
    finite_adapter(adapter)
    evidence.check(path/'steps.jsonl')
    with (path/'steps.jsonl').open() as steps:
        audit=verify_pilot10_step_stream(map(json.loads,steps),dataset.canonical_ids,dataset.target_tokens,run['epochs'])
    if (run['last_step']!=audit['last_step']
            or audit['supervised_tokens_per_epoch']!=run['training_token_accounting']['per_epoch_supervised_tokens']):
        raise ValueError('Actual journal differs from run/token ledger')
    state=audit_checkpoints(path,run,audit,evidence,adapter,contract_for(run))
    model,details=build_model(run['base_model'],vocabulary,torch.device('cpu'))
    if details!=run['model']:
        raise ValueError('Fresh model layout differs from trained layout')
    validate_adapter_config(model,final)
    validate_optimizer_layout(state,model,total_steps=run['budget']['total_updates'])
    del state
    model=load_adapter_exact(model,adapter)
    evidence.recheck()
    audit['checkpoints_verified']=len(audit.pop('checkpoint_progress'))
    audit.update(optimizer_layout_verified=True,final_adapter_equals_epoch2=True,
                 adapter_tensors=len(adapter),canonical_train_visits=2*len(dataset))
    return model,exported,run,corpus,dataset,audit


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('sft-run','snapshot','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--snapshot-sha256',required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        parser.error('CPU terminal requires no visible GPU')
    torch.set_num_threads(1)
    args.output=owned(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    git=revision()
    with args.output.open('x') as file:
        file.write('{}\n')
    hashes={n:sha256(ROOT/n) for n in SOURCES}
    started=time.monotonic()
    record=dict(kind='stage2_pilot10_portable_sft_terminal',status='running',git_revision=git,source_code_sha256=hashes,
        sft_run=str(owned(args.sft_run)),device='cpu',gpu_hours=0,started_utc=now(),test_dispatch_allowed=False,
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output,record)
    try:
        model,tokenizer,run,corpus,_,audit=load_completed(args.sft_run,args.snapshot,args.snapshot_sha256)
        if model.training or model.is_gradient_checkpointing or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Expected frozen CPU model with cache')
        ids=tokenizer.encode('Trajectory:',add_special_tokens=False)+tokenizer.convert_tokens_to_ids(
            ['<road_0>','<a_0>','<b_0>','<dur_0>'])
        inp=torch.tensor([ids],dtype=torch.long)
        with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
            result=model(input_ids=inp,attention_mask=torch.ones_like(inp),use_cache=True,return_dict=True)
        if (result.logits.shape!=(1,len(ids),len(tokenizer)) or not bool(torch.isfinite(result.logits).all())
                or result.past_key_values.get_seq_length()!=len(ids)):
            raise ValueError('Invalid synthetic loaded model output')
        corpus.evidence.recheck()
        if any(sha256(ROOT/n)!=h for n,h in hashes.items()):
            raise ValueError('Verifier code changed during terminal audit')
        record.update(status='passed',source_run_sha256=corpus.evidence.hashes[str(owned(args.sft_run)/'run.json')],
            source_experiment_id=run['experiment_id'],source_git_revision=run['git_revision'],
            city=run['city'],variant=run['variant'],task=run['task'],seed=run['seed'],training_audit=audit,
            synthetic_probe=dict(tokens=len(ids),vocabulary_size=len(tokenizer),finite_logits=True,
                cache_sequence_length=result.past_key_values.get_seq_length(),no_real_trip_or_target_input=True),
            artifact_sha256=corpus.evidence.hashes)
    except BaseException:
        record.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
        dump_json(args.output,record)


if __name__=='__main__':
    main()
