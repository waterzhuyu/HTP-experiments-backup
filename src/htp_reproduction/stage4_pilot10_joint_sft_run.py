"""Run scheduled H4 LoRA SFT with its own checkpoint replay and batch ledger."""
import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from . import stage4_pilot10_continuous_inputs as continuous
from . import stage4_pilot10_backbone_initialization as backbone
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import REFERENCE, REFERENCE_SHA
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage2_sft_core import CONFIG, adapter_state, build_model, make_optimizer, restore_checkpoint, save_checkpoint, train_update
from .stage2_text import TaskCollator, shared_special_tokens
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ARMS
from . import stage4_pilot10_token_initialization as token_init
from .stage4_pilot10_train_stream import JointTrainPacket


def expected_trace(folder,digest,packet,arm):
    folder=owned(folder)
    e=packet.evidence
    e.check(folder/'run.json',digest)
    r=json.loads((folder/'run.json').read_text())
    if (r.get('kind')!='stage4_pilot10_sft_stream_preflight' or r.get('status')!='completed'
            or r.get('packet_sha256')!=packet.digest or r.get('sft_updates')!=0
            or r.get('city')!=packet.record['city'] or r.get('variant')!=packet.record['variant']
            or r.get('test_dispatch_allowed') is not False or set(r['arms'])!=set(ARMS)):
        raise ValueError('Own completed CPU batch attestation required')
    module=ROOT/'src/htp_reproduction/stage4_pilot10_sft_stream_preflight.py'
    verify_code(r,e,paths=code_paths(module))
    plan=packet.record['arms'][arm]
    x=r['arms'][arm]
    if (x['updates']!=plan['planned_optimizer_steps'] or x['target_tokens']!=plan['target_tokens']
            or x['context_tokens']!=plan['context_tokens'] or x['samples']!=plan['train_examples']
            or x['ledger']!=arm+'_steps.jsonl'):
        raise ValueError('Planned physical budget differs from independent reader evidence')
    ledger=folder/x['ledger']
    e.check(ledger,x['ledger_sha256'])
    rows=[json.loads(line) for line in ledger.read_text().splitlines()]
    if len(rows)!=plan['planned_optimizer_steps'] or [x['update'] for x in rows]!=list(range(1,len(rows)+1)):
        raise ValueError('Preflight replay is missing physical updates')
    return rows


def check_batch(batch,event):
    if (len(batch.schedule)!=event['samples'] or batch.target_tokens!=event['target_tokens']
            or batch.context_tokens!=event['context_tokens'] or batch.task_counts!=event['task_counts']
            or batch.token_boundary_sha256!=event['token_boundary_sha256']):
        raise ValueError('Actual H4 batch differs from the attested physical update')


def update_from_event(packet,arm,event,model,optimizer,scheduler,collator,device,binder=None):
    batch=packet.batch(arm,event['epoch']-1,event['offset'])
    check_batch(batch,event)
    if binder is None:
        result=train_update(model,optimizer,scheduler,batch.examples,collator,device,
                           autocast_bf16=torch.device(device).type=='cuda')
    else:
        result=continuous.train_update(model,optimizer,scheduler,batch,collator,device,binder)
    if result['supervised_tokens']!=batch.target_tokens or result['samples']!=len(batch.schedule):
        raise ValueError('The actual assistant CE denominator or update size differs')
    return result


def vocab_and_base(packet):
    e=packet.evidence
    path=packet.root/'tokenizer'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    v=json.loads((packet.root/'shared_vocabulary.json').read_text())
    if (v['added_tokens']!=shared_special_tokens(packet.record['num_roads'])
            or len(tok)!=packet.record['vocabulary_size'] or v['vocabulary_size']!=len(tok)
            or tok.convert_tokens_to_ids(v['added_tokens'])!=v['added_ids']
            or tok.pad_token_id!=packet.record['pad_token_id'] or tok.eos_token_id!=packet.record['eos_token_id']):
        raise ValueError('Original Qwen RQ vocabulary or EOS contract changed')
    e.check(REFERENCE,REFERENCE_SHA)
    prior=json.loads(REFERENCE.read_text())['checkpoint_contract']
    if str(BASE_MODEL)!=prior['base_model']:
        raise ValueError('Original fixed Qwen base path required')
    files=prior['base_model_files_sha256']
    actual={p.name for p in BASE_MODEL.iterdir() if p.is_file() and p.suffix in {'.json','.safetensors','.txt','.model'}}
    if actual!=set(files):
        raise ValueError('Original fixed Qwen file inventory required')
    for name,d in files.items():
        e.check(BASE_MODEL/name,d)
    return tok,v,files


def bind_token_initialization(folder, digest, scheme, packet, vocabulary):
    folder = owned(folder)
    evidence = packet.evidence
    path = folder / 'run.json'
    evidence.check(path, digest)
    record = evidence.record(path)
    expected = dict(kind=token_init.KIND, status='completed', seed=token_init.SEED, split='train',
                    city=packet.record['city'], variant=packet.record['variant'], packet=str(packet.root),
                    packet_sha256=packet.digest, schemes=list(token_init.SCHEMES), test_dispatch_allowed=False,
                    row_file=token_init.ROW_FILE)
    if scheme not in token_init.SCHEMES or any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('Own completed token initialization packet and one requested scheme required')
    verify_code(record, evidence, paths=code_paths(token_init.__file__))
    file = folder / token_init.ROW_FILE
    evidence.check(file, record['row_sha256'])
    ids = token_init.token_ids(vocabulary)
    with np.load(file, allow_pickle=False) as archive:
        if set(archive.files) != {'token_ids', *token_init.SCHEMES}:
            raise ValueError('Unexpected token initialization tensors')
        values = archive[scheme]
        if (archive['token_ids'].dtype != np.int64 or archive['token_ids'].tolist() != ids
                or values.shape != (len(ids), record['hidden_size']) or values.dtype != np.float32
                or not np.isfinite(values).all() or len(ids) != record['rows']):
            raise ValueError('Initialization must cover only the actual RQ token rows')
    return dict(folder=str(folder), receipt_sha256=digest, scheme=scheme, rows_sha256=record['row_sha256']), (
        ids, torch.from_numpy(values))


@torch.no_grad()
def initialize_token_rows(model, ids, values):
    embed = model.get_input_embeddings().token_adapter
    head = model.get_output_embeddings().token_adapter
    parameter = embed.trainable_tokens_delta['default']
    if (parameter is not head.trainable_tokens_delta['default'] or not parameter.requires_grad
            or parameter.dtype != torch.float32 or values.shape != (len(ids), parameter.shape[1])):
        raise ValueError('Initialization requires the shared trainable FP32 RQ token rows')
    index = {token: i for i, token in enumerate(embed.token_indices['default'])}
    if len(set(ids)) != len(ids) or any(token not in index for token in ids):
        raise ValueError('Each initialized token must map to a unique trainable row')
    positions = torch.tensor([index[token] for token in ids], device=parameter.device)
    parameter.index_copy_(0, positions, values.to(parameter))


def initialized_model(vocabulary, device, a):
    init = getattr(a, 'backbone_recipe', None)
    if init is None:
        model, metadata = build_model(BASE_MODEL, vocabulary, device)
    else:
        model, metadata = backbone.build(BASE_MODEL, vocabulary, device, init)
    rows = getattr(a, 'initial_token_rows', None)
    if rows is not None:
        initialize_token_rows(model, *rows)
    return model, metadata


def compare_adapters(reference,actual,first_loss,second_loss):
    if set(reference)!=set(actual):
        raise ValueError('SFT replay changed the adapter parameter set')
    bad=sum(not torch.allclose(reference[k],actual[k],rtol=2e-4,atol=2e-6) for k in reference)
    max_diff=max(float((reference[k]-actual[k]).abs().max()) for k in reference)
    return dict(passed=bad==0 and math.isclose(first_loss,second_loss,rel_tol=2e-4,abs_tol=2e-4),
                tensors=len(reference),violating_tensors=bad,max_abs_difference=max_diff,
                original_loss=first_loss,replay_loss=second_loss,rtol=2e-4,atol=2e-6)


def engineering(a,packet,trace,tok,v,contract,device,record):
    # Use long actual updates from this exact arm for both context and loss stress.
    first=max(trace,key=lambda r:(r['context_tokens'],-r['update']))
    second=max((r for r in trace if r['update']!=first['update']),key=lambda r:(r['target_tokens'],-r['update']))
    chosen=[first,second]
    collator=TaskCollator(tok.pad_token_id)
    budget=contract['planned_updates']
    model,metadata=initialized_model(v,device,a)
    opt,sch=make_optimizer(model,budget)
    initial=adapter_state(model)
    actual_first=update_from_event(packet,a.arm,first,model,opt,sch,collator,device,getattr(a,'continuous_binder',None))
    c=a.output/'checkpoints/engineering_after_first'
    progress=dict(engineering_step=1,trace_updates=[x['update'] for x in chosen])
    save_checkpoint(c,model,opt,sch,contract=contract,progress=progress)
    actual_second=update_from_event(packet,a.arm,second,model,opt,sch,collator,device,getattr(a,'continuous_binder',None))
    expected=adapter_state(model)
    if not any(not torch.equal(initial[k],expected[k]) for k in initial if 'trainable_tokens_delta' in k):
        raise ValueError('Added token parameters were not updated in the engineering arm')
    del model,opt,sch,initial
    gc.collect()
    torch.cuda.empty_cache()
    model,_=initialized_model(v,device,a)
    opt,sch=make_optimizer(model,budget)
    if restore_checkpoint(c,model,opt,sch,contract=contract)!=progress:
        raise ValueError('Engineering restore progress differs')
    replay=update_from_event(packet,a.arm,second,model,opt,sch,collator,device,getattr(a,'continuous_binder',None))
    result=compare_adapters(expected,adapter_state(model),actual_second['loss'],replay['loss'])
    record.update(model=metadata,trace_updates=chosen,engineering_steps=[actual_first,actual_second,replay],
                  checkpoint_replay=result,training_updates=0,physical_engineering_updates=3)
    if not result['passed']:
        raise ValueError('Actual scheduled H4 CUDA replay over original tolerance')


def full(a,packet,trace,tok,v,contract,device,record):
    model,info=initialized_model(v,device,a)
    optimizer,scheduler=make_optimizer(model,contract['planned_updates'])
    collator=TaskCollator(tok.pad_token_id)
    record.update(model=info,epochs=[])
    num_tokens=0
    step_log=a.output/'steps.jsonl'
    with step_log.open('x') as events:
        for idx,event in enumerate(trace):
            before=time.monotonic()
            result=update_from_event(packet,a.arm,event,model,optimizer,scheduler,collator,device,getattr(a,'continuous_binder',None))
            num_tokens+=result['supervised_tokens']
            step=event['update']
            row=dict(preflight=event,seconds=time.monotonic()-before,**result)
            events.write(json.dumps(row,allow_nan=False)+'\n')
            events.flush()
            record.update(optimizer_steps=step,last_step=row)
            boundary=idx==len(trace)-1 or trace[idx+1]['epoch']!=event['epoch']
            if boundary or step%500==0:
                name=f"epoch_{event['epoch']:03d}" if boundary else f"update_{step:06d}"
                path=a.output/'checkpoints'/name
                m=save_checkpoint(path,model,optimizer,scheduler,contract=contract,
                                  progress=dict(global_step=step,epoch=event['epoch'],next_offset=event['offset']+event['samples']))
                record['latest_checkpoint']=dict(path=str(path),state_sha256=m['state_sha256'])
                if boundary:
                    record['epochs'].append(dict(epoch=event['epoch'],step=step,**record['latest_checkpoint']))
                dump_json(a.output/'run.json',record)
            if step%10==0 or step==1:
                print(json.dumps(row),flush=True)
    if len(trace)!=record['optimizer_steps'] or num_tokens!=packet.record['arms'][a.arm]['target_tokens']:
        raise ValueError('Completed H4 run does not match the attested ledger')
    final=a.output/'adapter'
    model.save_pretrained(final,safe_serialization=True,save_embedding_layers=False)
    tok.save_pretrained(final)
    dump_json(final/'shared_vocabulary.json',v)
    record.update(trained_target_tokens=num_tokens,steps_sha256=sha256(step_log),adapter=str(final),
                  adapter_sha256={str(p.relative_to(final)):sha256(p) for p in final.rglob('*') if p.is_file()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('packet','preflight','output'):
        p.add_argument('--'+x,type=Path,required=True)
    for x in ('packet-sha256','preflight-sha256'):
        p.add_argument('--'+x,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--mode',choices=('engineering','full'),required=True)
    p.add_argument('--engineering-run',type=Path)
    p.add_argument('--token-init',type=Path)
    p.add_argument('--token-init-sha256')
    p.add_argument('--token-init-scheme',choices=token_init.SCHEMES)
    p.add_argument('--backbone-init',choices=backbone.SCHEMES)
    p.add_argument('--continuous-plan',type=Path)
    p.add_argument('--continuous-plan-sha256')
    p.add_argument('--continuous-features',type=Path)
    p.add_argument('--continuous-features-sha256')
    a=p.parse_args()
    if a.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu) or (a.mode=='full')!=(a.engineering_run is not None):
        p.error('Set explicit CUDA visibility and supply the matching replay receipt for full runs')
    init_args = (a.token_init, a.token_init_sha256, a.token_init_scheme)
    if any(init_args) and not all(init_args):
        p.error('Supply the token initialization packet, SHA256, and selected scheme together')
    input_args = (a.continuous_plan, a.continuous_plan_sha256, a.continuous_features, a.continuous_features_sha256)
    if any(input_args) and not all(input_args):
        p.error('Continuous input requires both directories and both immutable manifest hashes')
    if sum((bool(a.backbone_init), any(init_args), any(input_args))) > 1:
        p.error('Use one matched ablation at a time')
    a.continuous_binder = None
    a.backbone_recipe = backbone.recipe(a.backbone_init) if a.backbone_init else None
    a.initial_token_rows = None
    torch.set_num_threads(2)
    git=revision()
    a.output=owned(a.output)
    a.output.mkdir(parents=True,exist_ok=False)
    hashes={k:sha256(ROOT/k) for k in code_paths(__file__)}
    r=dict(kind='stage4_pilot10_joint_sft_'+a.mode,status='running',arm=a.arm,mode=a.mode,seed=42,gpu=a.gpu,
        git_revision=git,source_code_sha256=hashes,test_dispatch_allowed=False,started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json',r)
    gpu_clock=None
    try:
        packet=JointTrainPacket(a.packet,a.packet_sha256)
        trace=expected_trace(a.preflight,a.preflight_sha256,packet,a.arm)
        tok,v,base_files=vocab_and_base(packet)
        token_contract = None
        if a.token_init is not None:
            token_contract, a.initial_token_rows = bind_token_initialization(
                a.token_init, a.token_init_sha256, a.token_init_scheme, packet, v)
        continuous_contract = None
        if a.continuous_plan is not None:
            continuous_contract = dict(plan=str(owned(a.continuous_plan)), plan_sha256=a.continuous_plan_sha256,
                                       features=str(owned(a.continuous_features)),
                                       features_sha256=a.continuous_features_sha256)
            a.continuous_binder = continuous.matched_inputs(
                continuous_contract, packet.digest, None, 'train', packet.evidence)
        budget=packet.record['arms'][a.arm]
        if budget['effective_batch']!=CONFIG['effective_batch']:
            raise ValueError('Physical schedule and core effective batch differ')
        recipe={**CONFIG,'epochs':budget['epochs'],'shuffle':'Verified predetermined per-task sample streams'}
        if a.backbone_recipe is not None:
            recipe['resize_mean_resizing'] = False
        with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH):
            r['launch_idle_recheck']=idle_unreserved(a.gpu)
            device=torch.device('cuda:0')
            torch.cuda.set_device(device)
            gpu_clock=time.monotonic()
            contract=dict(city=packet.record['city'],variant=packet.record['variant'],arm=a.arm,
                packet_sha256=a.packet_sha256,preflight_sha256=a.preflight_sha256,base_model_sha256=base_files,
                torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(device),
                capability=list(torch.cuda.get_device_capability(device)),sdpa_backend='math',
                config=recipe,planned_updates=len(trace))
            if continuous_contract is not None:
                contract['continuous_inputs'] = continuous_contract
            if a.backbone_recipe is not None:
                contract['backbone_initialization'] = a.backbone_recipe
            if token_contract is not None:
                contract['token_initialization'] = token_contract
            r.update(contract=contract,city=contract['city'],variant=contract['variant'],budget=budget)
            if a.mode=='full':
                gate_path=owned(a.engineering_run)
                gate=packet.evidence.record(gate_path/'run.json')
                if (gate.get('kind')!='stage4_pilot10_joint_sft_engineering' or gate.get('status')!='completed'
                        or gate.get('contract')!=contract or gate.get('checkpoint_replay',{}).get('passed') is not True):
                    raise ValueError('Actual same-arm and same-backend replay must pass first')
                verify_code(gate,packet.evidence,paths=list(hashes))
                r['engineering_run']=str(gate_path)
            dump_json(a.output/'run.json',r)
            (full if a.mode=='full' else engineering)(a,packet,trace,tok,v,contract,device,r)
        packet.evidence.recheck()
        if any(sha256(ROOT/name)!=h for name,h in hashes.items()):
            raise ValueError('H4 SFT source changed')
        r.update(status='completed',source_sha256=packet.evidence.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 gpu_hours=0 if gpu_clock is None else (time.monotonic()-gpu_clock)/3600)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
