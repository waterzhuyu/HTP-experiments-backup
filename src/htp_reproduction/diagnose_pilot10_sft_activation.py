"""Independent first-micro activation diagnostic; three updates, no SFT release or retry."""
import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np
import torch
from . import diagnose_pilot10_sft_replay as prior
from .common import ROOT, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .audit_pilot10_sft_replay import cpu_slot, reject_live_producer
from .stage2_pilot10_sft_run import authenticate
from .stage2_pilot10_sft_data import engineering_groups
from .stage2_sft_core import (adapter_state, answer_loss, build_model, make_optimizer,
    restore_checkpoint, save_checkpoint, train_update)
from .stage2_sft_run import index_digest
from .stage2_text import TaskCollator
from .diagnose_pilot10_sft_replay import (capture, clone_cpu, compare, persist_state,
    tensor_digest, idle_unreserved, verify_stop, RTOL, ATOL)

from . import diagnose_pilot10_sft_microtrace as micro
from . import pilot10_sft_activation_boundaries as boundaries
from . import analyze_pilot10_sft_saved_boundaries as saved
from .diagnose_pilot10_sft_microtrace import rng_fingerprint, optimizer_name_map, gradient_values, gradient_summary, compare_traces
from .pilot10_sft_activation_boundaries import qwen_boundary_modules

SOURCES=sorted(set(boundaries.SOURCES+saved.SOURCES+["src/htp_reproduction/diagnose_pilot10_sft_activation.py"]))
KIND="pilot10_first_micro_activation_diagnostic_evidence"
PATHS=saved.PATHS
BOUNDARIES=saved.BOUNDARIES
FLAGS=saved.FLAGS

class DeviceBoundaryRecorder(boundaries.BoundaryRecorder):
    """Keep hooks on original tensors; persist detached CPU copies without replacement."""
    def _tensor(self,value):
        result=super()._tensor(value.detach().cpu())
        result['requires_grad']=value.requires_grad
        result['source_device_type']=value.device.type
        return result


def trace_first_microbatch(model,batch,path,*,sample_ids,update_target_tokens,autocast_bf16):
    """Observe first micro only; caller owns complete update, state and admission."""
    path=Path(path)
    device=next(model.parameters()).device
    if (device.type not in ['cpu','cuda'] or any(p.device!=device for p in model.parameters())
            or any(b.device!=device for b in model.buffers())
            or any(not isinstance(t,torch.Tensor) or t.device!=device for t in batch.values())):
        raise ValueError('One consistent CPU-test or CUDA-production device required')
    if any(p.grad is not None for p in model.parameters()):raise ValueError('First microbatch requires empty gradients')
    if set(batch)!={'input_ids','attention_mask','labels'}:raise ValueError('Explicit collated batch contract required')
    shape=batch['input_ids'].shape
    if (len(shape)!=2 or not 1<=shape[0]<=2 or any(t.shape!=shape or t.dtype!=torch.long for t in batch.values())
            or len(sample_ids)!=shape[0] or any(type(i) is not int for i in sample_ids) or len(set(sample_ids))!=len(sample_ids)
            or type(update_target_tokens) is not int or update_target_tokens<int((batch['labels'][:,1:]!=-100).sum())
            or update_target_tokens<1 or type(autocast_bf16) is not bool):
        raise ValueError('One actual microbatch with complete-update denominator required')
    sites=qwen_boundary_modules(model)
    path.mkdir(parents=True,exist_ok=False)
    record=dict(kind=KIND,status='entered',sample_ids=list(sample_ids),update_target_tokens=update_target_tokens,
        autocast_bf16=autocast_bf16,sites=list(sites),events=[],tensor_files={},
        rng_before=rng_fingerprint(device),optimizer_updates=0,production_dispatch_allowed=False,
        release_gate=False,original_failure_root_cause_established=False,
        tolerance_note='Boundary differences are descriptive; original adapter/loss gate is not evaluated',
        scope='First microbatch of own diagnostic step2 only; hidden/input-ID boundary, no attention/rotary/cache kwargs or operator internals',
        initial_parameters={n:tensor_digest(p) for n,p in model.named_parameters()},
        initial_buffers={n:tensor_digest(b) for n,b in model.named_buffers()},
        model_configuration=model.config.to_dict(),
        existing_module_hook_counts={n:dict(pre=len(m._forward_pre_hooks),post=len(m._forward_hooks))
            for n,m in model.named_modules() if m._forward_pre_hooks or m._forward_hooks},
        numerical_environment=dict(torch=torch.__version__,device_type=device.type,threads=torch.get_num_threads(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
            cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
            sdpa=[torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled()],
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))
    observer=DeviceBoundaryRecorder(path,sites,record);observer.flush()
    try:
        model.train()
        with observer:
            observer.phase='forward'
            for key,value in batch.items():observer.emit('batch',key,'batch',value)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=autocast_bf16):
                loss=answer_loss(model,batch,update_target_tokens=update_target_tokens)
            observer.emit('loss','loss','loss',loss)
            record['loss']=float(loss.detach());record['rng_after_forward']=rng_fingerprint(device)
            if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite first-microbatch loss')
            observer.phase='backward';loss.backward()
            record['rng_after_backward']=rng_fingerprint(device)
            observer.phase='final_gradient'
            for name,param in model.named_parameters():
                if param.requires_grad:
                    observer.emit('parameter_gradient',name,name,param.grad,present=param.grad is not None)
            if observer.failure:raise ValueError('An observer callback failed: '+observer.failure)
            if any(not m['finite'] for m in record['tensor_files'].values()):raise ValueError('Nonfinite boundary evidence')
        if record['unclosed_calls']:raise ValueError('Unclosed selected module calls')
        record['status']='returned'
    except BaseException:
        record.update(status='failed',error=traceback.format_exc());raise
    finally:observer.flush()
    return record


def load_event_tensor(path,meta):
    file=Path(path)/meta['file']
    if sha256(file)!=meta['file_sha256']:raise ValueError('Tensor changed before paired load')
    value=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
    if tensor_digest(value)!={k:meta[k] for k in ['shape','dtype','sha256']}:raise ValueError('Paired tensor metadata changed')
    return value


def read_trace_manifest(path):
    """Authenticate all local component snapshots before weights_only CPU loading.

    This is artifact consistency; outer admission additionally binds producer Git,
    population, predecessor receipts and original failed sources. One tensor is loaded at a time.
    """
    path=Path(path).resolve();trace_sha=sha256(path/'trace.json');r=json.loads((path/'trace.json').read_text())
    if (r.get('kind')!=KIND or r.get('status')!='returned' or r.get('release_gate') is not False
            or r.get('original_failure_root_cause_established') is not False
            or r.get('production_dispatch_allowed') is not False or r.get('unclosed_calls')!={}):
        raise ValueError('Completed diagnostic boundary evidence required')
    references=[];entered={};closed=set()
    valid_kinds={'batch','loss','call_enter','call_return','call_no_output','input','output','input_gradient','output_gradient','parameter_gradient'}
    for i,e in enumerate(r['events']):
        if e.get('index')!=i:raise ValueError('Event index differs')
        if e.get('kind') not in valid_kinds or e.get('phase') not in ['forward','backward','final_gradient']:
            raise ValueError('Unknown event kind/phase')
        kind=e['kind'];call=e['call_id']
        if kind=='call_enter':
            if call in entered or e['site'] not in r['sites']:raise ValueError('Call identity differs')
            entered[call]=e['site']
        elif kind in ['call_return','call_no_output','input','output','input_gradient','output_gradient']:
            if entered.get(call)!=e['site']:raise ValueError('Missing invocation identity')
            if kind in ['call_return','call_no_output']:
                if call in closed:raise ValueError('Duplicate call closure')
                closed.add(call)
        has_tensor=kind in ['batch','loss','input','output','input_gradient','output_gradient'] or (kind=='parameter_gradient' and e.get('present') is True)
        if ('tensor' in e)!=has_tensor:raise ValueError('Event tensor presence differs')
        if 'tensor' in e:references.append(e['tensor']['file'])
    if set(entered)!=closed:raise ValueError('Invocation closure differs')
    if {str(f.relative_to(path)) for f in (path/'tensors').rglob('*') if f.is_file()}!=set(r['tensor_files']):
        raise ValueError('Snapshot file inventory differs')
    if len(references)!=len(set(references)) or set(references)!=set(r['tensor_files']):raise ValueError('Complete unique tensor inventory required')
    for name,meta in r['tensor_files'].items():
        f=path/name
        if (name!=meta['file'] or not name.startswith('tensors/') or f.suffix!='.pt'
                or f.is_symlink() or not f.resolve().is_relative_to(path/'tensors') or sha256(f)!=meta['file_sha256']):
            raise ValueError('Boundary tensor path/SHA differs')
        value=torch.load(f,map_location='cpu',weights_only=True)
        if (not isinstance(value,torch.Tensor) or tensor_digest(value)!={k:meta[k] for k in ['shape','dtype','sha256']}
                or not bool(torch.isfinite(value).all()) or meta.get('finite') is not True):
            raise ValueError('Boundary tensor metadata/finite differs')
        del value
    for e in r['events']:
        if 'tensor' in e and e['tensor']!=r['tensor_files'][e['tensor']['file']]:raise ValueError('Event tensor metadata differs')
    if sha256(path/'trace.json')!=trace_sha or any(sha256(path/n)!=m['file_sha256'] for n,m in r['tensor_files'].items()):
        raise ValueError('Evidence changed while reading')
    return r


def compare_boundary_traces(expected_path,actual_path,output):
    """Match invocation/phase event sequences then compare every persisted element."""
    output=Path(output)
    if output.exists():raise FileExistsError('Comparison output must be new')
    source_sha=[sha256(Path(p)/'trace.json') for p in [expected_path,actual_path]]
    e=read_trace_manifest(expected_path);a=read_trace_manifest(actual_path)
    for key in ['sample_ids','update_target_tokens','autocast_bf16','sites','rng_before','initial_parameters','initial_buffers','model_configuration','numerical_environment']:
        if e[key]!=a[key]:raise ValueError('Paired trace input contract differs: '+key)
    def identity(event):return {k:v for k,v in event.items() if k not in ['index','tensor']}
    rows=[];first=None
    for i in range(max(len(e['events']),len(a['events']))):
        x=e['events'][i] if i<len(e['events']) else None
        y=a['events'][i] if i<len(a['events']) else None
        row=dict(index=i,event=identity(x) if x else None,actual_event=identity(y) if y else None)
        if x is None or y is None or identity(x)!=identity(y) or ('tensor' in x)!=('tensor' in y):
            row.update(exact=False,reason='event_topology_or_presence_differs')
        elif 'tensor' in x:
            left=load_event_tensor(expected_path,x['tensor']);right=load_event_tensor(actual_path,y['tensor'])
            row['comparison']=compare(left,right,rtol=RTOL,atol=ATOL)
            del left,right
            row['exact']=row['comparison']['all_exact']
        else:row['exact']=True
        if not row['exact'] and first is None:first=i
        rows.append(row)
    result=dict(kind='diagnostic_activation_boundary_comparison',source_trace_sha256=source_sha,
        all_recorded_tensors_and_events_exact=first is None,first_observed_event_difference=first,events=rows,
        rng_after_forward_equal=e['rng_after_forward']==a['rng_after_forward'],
        rng_after_backward_equal=e['rng_after_backward']==a['rng_after_backward'],
        preexisting_module_hooks_equal=e['existing_module_hook_counts']==a['existing_module_hook_counts'],
        rtol=RTOL,atol=ATOL,descriptive_only=True,release_gate=False,original_failure_root_cause_established=False,
        limitations='Event order is observer order, not causal operator order. Hooks/copies/I/O perturb timing; tensor hooks may share aliases. No full unsupervised-position logits/attention internals or causal operator proof. Outer worker binds producer provenance.')
    # Local post-read consistency; external signed/committed provenance is absent.
    for p,h in zip([expected_path,actual_path],result['source_trace_sha256']):
        if sha256(Path(p)/'trace.json')!=h:raise ValueError('Trace changed during comparison')
    for p,r in [(expected_path,e),(actual_path,a)]:
        if any(sha256(Path(p)/n)!=m['file_sha256'] for n,m in r['tensor_files'].items()):raise ValueError('Tensor changed during comparison')
    with output.open('x') as f:json.dump(result,f,indent=2)
    return result

def traced_train_update(model,optimizer,scheduler,examples,collator,device,*,trace_dir,sample_ids,autocast_bf16=True):
    """Same math/order as pinned core.train_update; added observations can alter CUDA timing."""
    if not 1<=len(examples)<=64:raise ValueError('An update must contain 1..64 real samples')
    if len(sample_ids)!=len(examples) or len(set(sample_ids))!=len(sample_ids):raise ValueError('One canonical sample ID per row required')
    tokens=sum(sum(v!=-100 for v in e['labels'][1:]) for e in examples)
    if tokens<1:raise ValueError('No supervised tokens in update')
    trace_dir=Path(trace_dir);trace_dir.mkdir(parents=True,exist_ok=False)
    trace=dict(status='entered',sample_ids=[int(i) for i in sample_ids],supervised_tokens=tokens,
        optimizer_name_map=optimizer_name_map(model,optimizer),events=[],files={},release_gate=False)
    def emit(stage,**fields):
        trace['events'].append(dict(stage=stage,**fields));dump_json(trace_dir/'trace.json',trace)
    def save(name,value):
        path=trace_dir/(name+'.pt')
        with path.open('xb') as f:torch.save(value,f)
        trace['files'][name]=dict(path=str(path),sha256=sha256(path));return trace['files'][name]
    def named_state():
        return dict(parameters={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad},
            optimizer=clone_cpu(optimizer.state_dict()),scheduler=clone_cpu(scheduler.state_dict()))
    emit('begin',rng=rng_fingerprint(device))
    model.train();optimizer.zero_grad(set_to_none=True);total_loss=0.
    lr=optimizer.param_groups[0]['lr']
    for offset in range(0,len(examples),2):
        batch={k:v.to(device) for k,v in collator(examples[offset:offset+2]).items()}
        emit('micro_input',offset=offset,sample_ids=trace['sample_ids'][offset:offset+2],
            batch={k:tensor_digest(v) for k,v in batch.items()},rng=rng_fingerprint(device))
        if offset==0:
            observed=trace_first_microbatch(model,batch,trace_dir/'first_micro',
                sample_ids=trace['sample_ids'][:2],update_target_tokens=tokens,autocast_bf16=autocast_bf16)
            loss_value=observed['loss']
            emit('micro_forward',offset=offset,rng=observed['rng_after_forward'])
        else:
            with torch.autocast(device_type=torch.device(device).type,dtype=torch.bfloat16,enabled=autocast_bf16):
                loss=answer_loss(model,batch,update_target_tokens=tokens)
            emit('micro_forward',offset=offset,rng=rng_fingerprint(device))
            if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite SFT loss')
            loss.backward();loss_value=float(loss.detach())
        total_loss+=loss_value
        emit('micro_backward',offset=offset,loss=loss_value,rng=rng_fingerprint(device),
            accumulated_gradients=gradient_summary(model))
    save('preclip_gradients',gradient_values(model));emit('preclip',rng=rng_fingerprint(device))
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    save('postclip_gradients',gradient_values(model));emit('postclip',returned_norm=float(norm),rng=rng_fingerprint(device))
    save('before_optimizer',named_state());emit('before_optimizer',rng=rng_fingerprint(device))
    optimizer.step()
    save('after_optimizer',named_state());emit('after_optimizer',rng=rng_fingerprint(device))
    scheduler.step();optimizer.zero_grad(set_to_none=True)
    if any(not bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad):
        raise ValueError('Nonfinite trained adapter/token parameter')
    result=dict(loss=total_loss,supervised_tokens=tokens,samples=len(examples),microbatches=math.ceil(len(examples)/2),
        learning_rate=lr,gradient_norm=float(norm))
    trace.update(status='returned',metrics=result);emit('returned',rng=rng_fingerprint(device))
    return result


def trace_probe(factory,rows,collator,device,output,contract,record,*,sample_ids=None,autocast_bf16=True,eval_check=None):
    """Two continuous updates, then restore own step1 and replay step2 once."""
    if sample_ids is None or len(sample_ids)!=2 or len(rows)!=2 or any(len(x)!=len(y) for x,y in zip(sample_ids,rows)):raise ValueError('Explicit group sample IDs required')
    def step(model,opt,sched,batch,label):
        record.setdefault('updates',[]).append(dict(label=label,status='entered'))
        dump_json(output/'run.json',record)
        if label=='continuous_step1':
            metrics=train_update(model,opt,sched,batch,collator,device,autocast_bf16=autocast_bf16)
        else:
            metrics=traced_train_update(model,opt,sched,batch,collator,device,trace_dir=output/label,
                sample_ids=sample_ids[1],autocast_bf16=autocast_bf16)
        record['updates'][-1].update(status='returned',metrics=metrics)
        dump_json(output/'run.json',record)
        return metrics
    model,opt,sched=factory()
    persist_state(output,'initial',capture(model,opt,sched,device),record)
    if eval_check is not None:record['dense_answer_only_eval']=eval_check(model)
    first=step(model,opt,sched,rows[0],'continuous_step1')
    checkpoint=output/'checkpoints/update_000001'
    save_checkpoint(checkpoint,model,opt,sched,contract=contract,progress=dict(global_step=1,mode='engineering'))
    reference=capture(model,opt,sched,device)
    persist_state(output,'before_continuous_step2',reference,record)
    second=step(model,opt,sched,rows[1],'continuous_step2')
    expected=capture(model,opt,sched,device)
    persist_state(output,'after_continuous_step2',expected,record)
    del model,opt,sched;gc.collect()
    if torch.device(device).type=='cuda':torch.cuda.empty_cache()
    model,opt,sched=factory()
    persist_state(output,'before_restore',capture(model,opt,sched,device),record)
    restore_checkpoint(checkpoint,model,opt,sched,contract=contract)
    restored=capture(model,opt,sched,device)
    persist_state(output,'after_restore',restored,record)
    # Both core and traced updates call model.train(); preserve raw modes, compare numerical state separately.
    numerical=lambda state:{k:v for k,v in state.items() if k!='module_training'}
    immediate=compare(numerical(reference),numerical(restored),rtol=0,atol=0)
    record['raw_restore_modes_match']=reference['module_training']==restored['module_training']
    record['mode_normalization']='Core/traced updates call model.train() before every update'
    dump_json(output/'immediate_restore_comparison.json',immediate)
    record['immediate_restore_all_exact']=immediate['all_exact']
    dump_json(output/'run.json',record)
    if not immediate['all_exact']:
        record['diagnosis']='immediate_restore_difference';return
    replay=step(model,opt,sched,rows[1],'restored_step2')
    actual=capture(model,opt,sched,device)
    persist_state(output,'after_restored_step2',actual,record)
    full=compare(expected,actual)
    adapters=compare(expected['adapter'],actual['adapter'])
    dump_json(output/'replay_all_state_comparison.json',full)
    dump_json(output/'replay_adapter_comparison.json',adapters)
    loss_close=math.isclose(replay['loss'],second['loss'],rel_tol=2e-4,abs_tol=2e-4)
    record.update(replay_adapter_within_original_tolerance=adapters['all_within_tolerance'],
        replay_loss_within_original_tolerance=loss_close,replay_all_state_exact=full['all_exact'],
        diagnosis='no_adapter_loss_mismatch_observed' if adapters['all_within_tolerance'] and loss_close else 'replay_difference',
        original_failure_root_cause_established=False)
    dump_json(output/'run.json',record)

    record['microtrace_comparison']=compare_traces(output/'continuous_step2',output/'restored_step2',output/'microtrace_comparison.json')
    dump_json(output/'run.json',record)
    record['activation_boundary_comparison']=compare_boundary_traces(
        output/'continuous_step2/first_micro',output/'restored_step2/first_micro',output/'activation_boundary_comparison.json')
    dump_json(output/'run.json',record)


def owned(value, parent):
    p = Path(value)
    if not p.is_absolute() or p != p.resolve() or not p.is_relative_to(parent): raise ValueError('Canonical owned path required')
    return p


def verify_microtrace_metadata(review, output):
    source = owned(review['microtrace'], ROOT / 'artifacts/diagnostics')
    receipt = owned(review['receipt'], ROOT / 'artifacts/queues')
    if source == output or receipt != ROOT / 'artifacts/queues' / source.name / 'completion_receipt.json':
        raise ValueError('Source/receipt ownership differs')
    reject_live_producer(source)
    pins = {str(source / 'run.json'): review['microtrace_run_sha256'], str(receipt): review['receipt_sha256']}
    def check(p, digest):
        if sha256(p) != digest: raise ValueError('Authenticated source SHA differs: ' + str(p))
        pins[str(p)] = digest
    for p, digest in list(pins.items()): check(Path(p), digest)
    r, receipt_record = [json.loads(Path(p).read_text()) for p in pins]
    if (r.get('kind') != 'pilot10_sft_microtrace_diagnostic' or r.get('status') != 'diagnostic_completed'
            or r.get('diagnosis') != 'replay_difference' or r.get('output') != str(source)
            or r.get('experiment_id') != source.name or r.get('immediate_restore_all_exact') is not True
            or any(r.get(k) is not v for k, v in FLAGS.items())): raise ValueError('Completed closed microtrace required')
    required = dict(kind='explicit_microtrace_completion_receipt', status='completed_with_replay_difference',
        experiment_id=source.name, exit_code=0, no_matching_process_after_exit=True,
        manifest_path=str(source / 'run.json'), manifest_sha256=review['microtrace_run_sha256'], git_revision=r['git_revision'],
        release_gate=False, sft_release_allowed=False, automatic_retry_allowed=False)
    if any(type(receipt_record.get(k)) is not type(v) or receipt_record[k] != v for k, v in required.items()):
        raise ValueError('Microtrace completion receipt differs')
    producer = r['source_code_sha256']
    if producer != review['producer_source_sha256'] or set(producer) != set(micro.SOURCES): raise ValueError('Complete 52-file producer closure required')
    for n, digest in producer.items():
        path = owned(str(ROOT / n), ROOT)
        if Path(n).is_absolute(): raise ValueError('Relative source inventory required')
        check(path, digest)
        if hashlib.sha256(subprocess.check_output(['git', 'show', r['git_revision'] + ':' + n], cwd=ROOT)).hexdigest() != digest:
            raise ValueError('Producer Git differs')
    evidence = r['evidence_files_sha256']
    expected = {'initial.pt', 'before_continuous_step2.pt', 'after_continuous_step2.pt', 'before_restore.pt',
        'after_restore.pt', 'after_restored_step2.pt', 'immediate_restore_comparison.json',
        'replay_all_state_comparison.json', 'replay_adapter_comparison.json', 'microtrace_comparison.json',
        'checkpoints/update_000001/checkpoint.json', 'checkpoints/update_000001/state.pt'}
    expected |= {path + '/' + name + '.pt' for path in PATHS for name in BOUNDARIES}
    expected |= {path + '/trace.json' for path in PATHS}
    if set(evidence) != expected: raise ValueError('Complete 22 evidence files required')
    for n, digest in evidence.items(): check(owned(str(source / n), source), digest)
    # Bind old failed/stop bytes without deserializing an earlier checkpoint.
    inputs = r['source_inputs_sha256']
    if len(inputs) != 3: raise ValueError('Original failed run/state/stop bindings required')
    failed_paths = [Path(n) for n in inputs if Path(n).name == 'run.json']
    stop_paths = [Path(n) for n in inputs if Path(n).name == 'stopped_engineering_failure_20261114.json']
    if len(failed_paths) != 1 or len(stop_paths) != 1: raise ValueError('Original failure identity missing')
    failed_path, stop_path = failed_paths[0], stop_paths[0]
    if str(failed_path.parent / 'checkpoints/update_000001/state.pt') not in inputs:
        raise ValueError('Original failed step1 binding differs')
    for n, digest in inputs.items(): check(owned(n, ROOT / 'artifacts'), digest)
    failed = json.loads(failed_path.read_text()); stop = json.loads(stop_path.read_text())
    if (failed.get('status') != 'failed' or failed.get('kind') != 'stage2_pilot10_sft_engineering'
            or failed.get('seed') != 42 or failed.get('data_fraction') != .1
            or failed.get('experiment_id') != r.get('source_experiment_id')
            or failed_path.parent.name != failed['experiment_id']): raise ValueError('Original failed pilot10 source differs')
    required_stop = dict(status='stopped_requires_review', automatic_retry_allowed=False,
        restart_original_queue_allowed=False, failed_experiment_id=failed['experiment_id'],
        failed_run_sha256=inputs[str(failed_path)])
    if any(type(stop.get(k)) is not type(v) or stop[k] != v for k, v in required_stop.items()):
        raise ValueError('Original stopped audit differs')
    for key in ['failure_files_sha256', 'controller_files_sha256']:
        if not stop.get(key): raise ValueError('Missing frozen stop inventory')
        for n, digest in stop[key].items(): check(owned(str(ROOT / n), ROOT / 'artifacts'), digest)
    runtime = stop_path.parent / 'runtime'
    if json.loads((runtime / 'state.json').read_text()).get('status') != 'stopped_requires_review':
        raise ValueError('Original failed controller is no longer stopped')
    reject_live_producer(failed_path.parent); reject_live_producer(runtime)
    for branch in PATHS:
        trace=json.loads((source/branch/'trace.json').read_text())
        if trace.get('status')!='returned' or trace.get('release_gate') is not False or set(trace.get('files',{}))!=set(BOUNDARIES):
            raise ValueError('Closed microtrace boundary inventory required')
        for name in BOUNDARIES:
            file=source/branch/(name+'.pt')
            if trace['files'][name]!=dict(path=str(file),sha256=evidence[branch+'/'+name+'.pt']):
                raise ValueError('Microtrace boundary metadata differs')
    return pins

def validate_review(review,output,failed_run,hashes):
    if review.get('kind')!='explicit_pilot10_activation_diagnostic_review':raise ValueError('New activation review required')
    common=copy.deepcopy(review);common['kind']='explicit_pilot10_replay_diagnostic_review'
    prior.validate_review(common,output,failed_run,hashes)
    if review.get('original_numerical_gate_resolved') is not False:raise ValueError('Original numerical gate remains unresolved')
    for key,fields in [('microtrace_binding',['microtrace','receipt']),('analysis_binding',['analysis','receipt'])]:
        binding=review.get(key)
        if not isinstance(binding,dict):raise ValueError('Both completed predecessor bindings required')
        for field in fields:
            if not isinstance(binding.get(field),str) or not Path(binding[field]).is_absolute():raise ValueError('Explicit predecessor path required')
            if Path(binding[field]).resolve()==output:raise ValueError('New diagnostic cannot reuse predecessor ID')
        for field in ['run_sha256' if key=='analysis_binding' else 'microtrace_run_sha256','receipt_sha256']:
            h=binding.get(field)
            if not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):raise ValueError('Explicit predecessor SHA required')
        if not isinstance(binding.get('producer_source_sha256'),dict) or not binding['producer_source_sha256']:
            raise ValueError('Complete producer source inventory required')


def verify_predecessors(review,failed_run,output):
    """Bind complete closed microtrace and CPU analysis, hashing old PT without loading."""
    binding=review['microtrace_binding'];pins=verify_microtrace_metadata(binding,output)
    expected={str(failed_run/'run.json'):review['failed_run_sha256'],
        str(failed_run/'checkpoints/update_000001/state.pt'):review['failed_state_sha256'],
        str(Path(review['stopped_queue_audit'])):review['stopped_queue_audit_sha256']}
    if any(pins.get(p)!=h for p,h in expected.items()):raise ValueError('Different original failed source')
    b=review['analysis_binding'];path=owned(b['analysis'],ROOT/'artifacts/diagnostics')
    receipt=owned(b['receipt'],ROOT/'artifacts/queues')
    if path==output or path==Path(binding['microtrace']) or receipt!=ROOT/'artifacts/queues'/path.name/'completion_receipt.json':
        raise ValueError('Analysis identity/receipt differs')
    if sha256(path/'run.json')!=b['run_sha256'] or sha256(receipt)!=b['receipt_sha256']:raise ValueError('Analysis run/receipt SHA differs')
    r=json.loads((path/'run.json').read_text());rec=json.loads(receipt.read_text())
    required=dict(kind='pilot10_saved_boundary_cpu_analysis',status='analysis_completed',experiment_id=path.name,
        output=str(path),device='cpu',cpu_threads=1,model_constructions=0,forward_calls=0,optimizer_step_calls=0,
        analyzed_boundary_files=8,**FLAGS)
    if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in required.items()):raise ValueError('Completed CPU analysis contract differs')
    if r.get('source_inputs_sha256')!=pins:raise ValueError('Analysis must bind exact complete microtrace/failed/stop inventory')
    producer=r['source_code_sha256']
    if producer!=b['producer_source_sha256'] or set(producer)!=set(saved.SOURCES):raise ValueError('Complete CPU analysis producer closure required')
    for n,h in producer.items():
        f=owned(str(ROOT/n),ROOT)
        if Path(n).is_absolute() or sha256(f)!=h or hashlib.sha256(subprocess.check_output(['git','show',r['git_revision']+':'+n],cwd=ROOT)).hexdigest()!=h:
            raise ValueError('Analysis current/producer Git differs')
    results=r.get('result_files_sha256',{})
    if set(results)!={'continuous_step2_reference.json','restored_step2_reference.json','paired_gradient_reference.json'}:
        raise ValueError('Complete three analysis results required')
    for n,h in results.items():
        if sha256(owned(str(path/n),path))!=h:raise ValueError('Analysis result SHA differs')
    contract=dict(kind='explicit_saved_boundary_analysis_completion_receipt',status='analysis_completed_engineering_only',
        experiment_id=path.name,exit_code=0,no_matching_process_after_exit=True,
        manifest_path=str(path/'run.json'),manifest_sha256=b['run_sha256'],git_revision=r['git_revision'],
        source_input_count=len(pins),source_inputs_sha_all_equal=True,source_code_count=len(producer),
        current_and_producer_git_sha_all_equal=True,result_files_sha256=results,release_gate=False,
        sft_release_allowed=False,automatic_retry_allowed=False,original_failure_root_cause_established=False)
    if any(type(rec.get(k)) is not type(v) or rec[k]!=v for k,v in contract.items()):raise ValueError('Analysis exit receipt contract differs')
    for field,filename in [('exit_sha256','exit.json'),('launch_sha256','launch.json'),
            ('launch_observation_sha256','launch_observation.json'),('worker_log_sha256','worker.log')]:
        if sha256(receipt.parent/filename)!=rec.get(field):raise ValueError('Analysis mechanical evidence SHA differs')
    exit_record=json.loads((receipt.parent/'exit.json').read_text())
    if type(exit_record.get('exit_code')) is not int or exit_record['exit_code']!=0:raise ValueError('Analysis mechanical exit differs')
    reject_live_producer(path)
    return dict(microtrace=binding,analysis=b,source_inputs_sha256=pins,analysis_results_sha256=results,
        prior_tensor_states_loaded=False,release_gate=False,original_failure_root_cause_established=False)


def execute(a,record,review):
    record['predecessor_binding']=verify_predecessors(review,a.failed_run,a.output)
    source=json.loads((a.failed_run/'run.json').read_text())
    if (source.get('status')!='failed' or source.get('kind')!='stage2_pilot10_sft_engineering'
            or source.get('seed')!=42 or source.get('data_fraction')!=.1
            or 'checkpoint replay changed adapter/token parameters' not in source.get('error','')):
        raise ValueError('Original failed10% replay source required')
    reject_live_producer(a.failed_run)
    checks={a.failed_run/'run.json':review['failed_run_sha256'],
        a.failed_run/'checkpoints/update_000001/state.pt':review['failed_state_sha256'],
        Path(review['stopped_queue_audit']):review['stopped_queue_audit_sha256']}
    stop=json.loads(Path(review['stopped_queue_audit']).read_text())
    # Bind frozen stop evidence and independently reject live old controller.
    verify_stop(stop,source,review)
    for p,h in checks.items():
        if sha256(p)!=h:raise ValueError('Frozen failed evidence changed: '+str(p))
    for name,digest in source['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest or hashlib.sha256(subprocess.check_output(
                ['git','show',source['git_revision']+':'+name],cwd=ROOT)).hexdigest()!=digest:
            raise ValueError('Original producer source/Git mismatch')
    command=source['command'];kwargs={}
    for name in ['city','variant','task','tokenizer','manifest','encoded','corpus','verification','matching','labels']:
        flag='--'+name;value=command[command.index(flag)+1] if flag in command else None
        kwargs[name]=Path(value) if value is not None and name not in ['city','variant','task'] else value
    args=SimpleNamespace(**kwargs,mode='engineering',engineering_run=None)
    current=copy.deepcopy(source)
    corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,current)
    original=json.loads((a.failed_run/'checkpoints/update_000001/checkpoint.json').read_text())
    if contract!=original['contract'] or original['state_sha256']!=review['failed_state_sha256']:
        raise ValueError('Reauthenticated population/task/base contract differs')
    groups=engineering_groups(dataset);rows=[[dataset[i] for i in g] for g in groups]
    selection=[dict(samples=len(g),index_sha256=index_digest(g),traj_ids_sha256=index_digest(dataset.canonical_ids[g])) for g in groups]
    if selection!=source['engineering_selection']['groups']:raise ValueError('Original engineering rows differ')
    record.update(source_experiment_id=source['experiment_id'],source_git_revision=source['git_revision'],
        source_inputs_sha256={str(p):h for p,h in checks.items()},selection=selection,
        contract=contract,original_failed_checkpoint_used='Evidence binding only; fresh diagnostic step1 is replayed',
        cpu_queue_compatibility='Shared CPU slot held throughout; visible ROOT cwd/argv may defer CPU queue until diagnostic exits')
    record['cuda_before_allocation_idle']=idle_unreserved(a.gpu)
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    record['gpu_started_utc']=datetime.now(timezone.utc).isoformat();record['_gpu_clock']=time.monotonic()
    record['numerical_environment']=dict(torch=torch.__version__,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        sdpa_flash=torch.backends.cuda.flash_sdp_enabled(),sdpa_math=torch.backends.cuda.math_sdp_enabled(),
        sdpa_mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),cpu_threads=torch.get_num_threads(),
        gpu_name=torch.cuda.get_device_name(0),gpu_capability=list(torch.cuda.get_device_capability(0)))
    def factory():
        model,details=build_model(base,vocabulary,device)
        if details!=source['model']:raise ValueError('Real1.7B model layout differs')
        opt,sched=make_optimizer(model,current['budget']['total_updates'])
        return model,opt,sched
    collator=TaskCollator(tokenizer.pad_token_id)
    def eval_check(model):
        model.eval();batch={k:v.to(device) for k,v in collator(rows[0][:2]).items()}
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            dense=float(model(**batch,use_cache=False).loss)
            sparse=float(answer_loss(model,batch,update_target_tokens=int((batch['labels']!=-100).sum())))
        result=dict(dense=dense,answer_only=sparse,within_original_tolerance=math.isclose(dense,sparse,rel_tol=2e-4,abs_tol=2e-4))
        if not result['within_original_tolerance']:raise ValueError('Dense/answer-only diagnostic loss mismatch')
        return result
    trace_probe(factory,rows,collator,device,a.output,contract,record,
        sample_ids=[[int(dataset.canonical_ids[i]) for i in g] for g in groups],eval_check=eval_check)
    corpus.evidence.recheck()
    for p,h in checks.items():
        if sha256(p)!=h:raise ValueError('Failed source changed during diagnosis')
    verify_stop(stop,source,review)
    for name,h in current['base_model_files_sha256'].items():
        if sha256(base/name)!=h:raise ValueError('Base changed during diagnosis')

    verify_predecessors(review,a.failed_run,a.output)

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--failed-run',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve();a.failed_run=a.failed_run.resolve();a.review=a.review.resolve()
    if (Path.cwd()!=ROOT or a.gpu<0 or any(os.environ.get(n)!='2' for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']) or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu)
            or not a.output.is_relative_to(ROOT/'artifacts/diagnostics') or 'pilot10' not in a.output.name
            or a.output.is_relative_to(a.failed_run)):
        p.error('Explicit one GPU and separate pilot10 diagnostic output required')
    git=revision();review=json.loads(a.review.read_text())
    subprocess.check_call(['git','ls-files','--error-unmatch',str(a.review.relative_to(ROOT))],cwd=ROOT,stdout=subprocess.DEVNULL)
    if hashlib.sha256(subprocess.check_output(['git','show',git+':'+str(a.review.relative_to(ROOT))],cwd=ROOT)).hexdigest()!=sha256(a.review):raise ValueError('Review is not committed at producer revision')
    hashes={n:sha256(ROOT/n) for n in SOURCES};validate_review(review,a.output,a.failed_run,hashes)
    if any((ROOT/'artifacts').glob('**/'+a.output.name)):raise FileExistsError('Any historical diagnostic ID forbids reuse')
    torch.set_num_threads(2)
    # Keep real argv/cwd visible. No controller or launch retry is provided.
    with claim_gpus([a.gpu]),cpu_slot():
        initial=idle_unreserved(a.gpu);a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
        r=dict(kind='pilot10_sft_activation_diagnostic',status='running',experiment_id=a.output.name,output=str(a.output),
            git_revision=git,source_code_sha256=hashes,review_sha256=sha256(a.review),initial_idle=initial,
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],gpu=a.gpu,seed=42,
            started_utc=datetime.now(timezone.utc).isoformat(),release_gate=False,sft_release_allowed=False,
            automatic_retry_allowed=False,test_dispatch_allowed=False,full_dispatch_allowed=False,
            formal_hypothesis_result=False,original_failure_root_cause_established=False)
        dump_json(a.output/'run.json',r)
        try:
            execute(a,r,review)
            if any(sha256(ROOT/n)!=h for n,h in hashes.items()):raise ValueError('Diagnostic source changed')
            r['status']='diagnostic_completed'
        except BaseException:r.update(status='diagnostic_failed',error=traceback.format_exc());raise
        finally:
            if '_gpu_clock' in r:r['gpu_seconds']=time.monotonic()-r.pop('_gpu_clock')
            r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat(),
                gpu_hours=r.get('gpu_seconds',0)/3600)
            r['evidence_files_sha256']={str(f.relative_to(a.output)):sha256(f) for f in a.output.rglob('*') if f.is_file() and f.name!='run.json'}
            dump_json(a.output/'run.json',r)


if __name__=='__main__':main()
