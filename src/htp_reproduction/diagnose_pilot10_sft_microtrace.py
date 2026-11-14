"""Independent per-micro pilot10 replay evidence; never releases SFT or retries an ID."""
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

SOURCES=sorted(set(prior.SOURCES+['src/htp_reproduction/diagnose_pilot10_sft_microtrace.py']))


def rng_fingerprint(device):
    py=random.getstate();npstate=np.random.get_state()
    return dict(python_sha256=hashlib.sha256(repr(py).encode()).hexdigest(),
        numpy_algorithm=npstate[0],numpy_keys=tensor_digest(torch.from_numpy(npstate[1].copy())),
        numpy_position=int(npstate[2]),numpy_has_gauss=int(npstate[3]),numpy_cached_gaussian=float(npstate[4]),
        torch=tensor_digest(torch.get_rng_state()),
        cuda=[tensor_digest(v) for v in torch.cuda.get_rng_state_all()] if torch.device(device).type=='cuda' else [])


def optimizer_name_map(model,optimizer):
    # Derive serialized slot IDs by zipping actual optimizer objects with state_dict groups,
    # never infer identity from a tensor shape or a presumed parameter order.
    names={id(p):name for name,p in model.named_parameters() if p.requires_grad}
    serialized=optimizer.state_dict();out=[];seen=set();slots=set()
    if len(serialized['param_groups'])!=len(optimizer.param_groups):raise ValueError('Optimizer group count differs')
    for gi,(group,saved) in enumerate(zip(optimizer.param_groups,serialized['param_groups'])):
        if len(group['params'])!=len(saved['params']):raise ValueError('Optimizer parameter count differs')
        for pi,(p,slot) in enumerate(zip(group['params'],saved['params'])):
            if id(p) not in names or id(p) in seen or slot in slots:raise ValueError('Optimizer identity is not bijective')
            seen.add(id(p));slots.add(slot)
            out.append(dict(name=names[id(p)],group=gi,position=pi,slot=slot,shape=list(p.shape),dtype=str(p.dtype)))
    if seen!=set(names):raise ValueError('Optimizer omits a trainable parameter')
    return out


def gradient_values(model):
    return {name:None if p.grad is None else p.grad.detach().cpu().clone()
        for name,p in model.named_parameters() if p.requires_grad}


def gradient_summary(model):
    result={}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if p.grad is None:result[name]=dict(present=False);continue
        g=p.grad.detach().cpu().contiguous()
        finite=bool(torch.isfinite(g).all())
        # Float64 diagnostics run on an owned CPU view and are never used to update gradients.
        flat=g.reshape(-1);sq=0.;maximum=0.;nonzero=0
        if finite:
            for start in range(0,flat.numel(),65536):
                x=flat[start:start+65536].double();sq+=float((x*x).sum())
                if x.numel():maximum=max(maximum,float(x.abs().max()))
                nonzero+=int(torch.count_nonzero(x))
        result[name]=dict(present=True,**tensor_digest(g),finite=finite,
            l2_float64=math.sqrt(sq) if finite else None,max_abs=maximum if finite else None,
            nonzero=nonzero if finite else None)
    return result


def traced_train_update(model,optimizer,scheduler,examples,collator,device,*,trace_dir,sample_ids,autocast_bf16=True):
    """Same math/order as pinned core.train_update; added observations can alter CUDA timing."""
    if not 1<=len(examples)<=64:raise ValueError('An update must contain 1..64 real samples')
    if len(sample_ids)!=len(examples):raise ValueError('One canonical sample ID per row required')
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
        with torch.autocast(device_type=torch.device(device).type,dtype=torch.bfloat16,enabled=autocast_bf16):
            loss=answer_loss(model,batch,update_target_tokens=tokens)
        emit('micro_forward',offset=offset,rng=rng_fingerprint(device))
        if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite SFT loss')
        loss.backward();total_loss+=float(loss.detach())
        emit('micro_backward',offset=offset,loss=float(loss.detach()),rng=rng_fingerprint(device),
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


def compare_traces(expected_dir,actual_dir,output):
    expected_dir=Path(expected_dir);actual_dir=Path(actual_dir)
    e=json.loads((expected_dir/'trace.json').read_text());a=json.loads((actual_dir/'trace.json').read_text())
    if e['status']!='returned' or a['status']!='returned':raise ValueError('Only two returned traces may be compared')
    report=dict(rtol=RTOL,atol=ATOL,release_gate=False,original_failure_root_cause_established=False,
        first_observed_difference=None,events=[],boundaries={},
        limitation='Earliest recorded difference is not necessarily the first causal operation; hashes do not quantify per-micro tensor error. Instrumentation changes timing. Boundary values use original tolerance; no new acceptance gate.')
    def mark(stage,field):
        if report['first_observed_difference'] is None:report['first_observed_difference']=dict(stage=stage,field=field)
    for key in ['sample_ids','supervised_tokens','optimizer_name_map']:
        same=e[key]==a[key];report[key+'_exact']=same
        if not same:mark('identity',key)
    if len(e['events'])!=len(a['events']):raise ValueError('Trace event count differs')
    for i,(left,right) in enumerate(zip(e['events'],a['events'])):
        if (left['stage'],left.get('offset'))!=(right['stage'],right.get('offset')):raise ValueError('Trace event order differs')
        unequal=[k for k in sorted(set(left)|set(right)) if left.get(k)!=right.get(k)]
        item=dict(index=i,stage=left['stage'],offset=left.get('offset'),exact=not unequal,different_fields=unequal)
        if 'accumulated_gradients' in unequal:
            item['nonexact_gradient_names']=[k for k in sorted(set(left['accumulated_gradients'])|set(right['accumulated_gradients']))
                if left['accumulated_gradients'].get(k)!=right['accumulated_gradients'].get(k)]
        report['events'].append(item)
    for name in ['preclip_gradients','postclip_gradients','before_optimizer','after_optimizer']:
        files=[]
        for directory,trace in [(expected_dir,e),(actual_dir,a)]:
            path=directory/(name+'.pt');entry=trace['files'][name]
            if Path(entry['path']).resolve()!=path.resolve() or sha256(path)!=entry['sha256']:raise ValueError('Boundary SHA/path differs')
            files.append(path)
        # Owned, SHA-authenticated local state; never load predecessor diagnostic tensors.
        left=torch.load(files[0],map_location='cpu',weights_only=False);right=torch.load(files[1],map_location='cpu',weights_only=False)
        report['boundaries'][name]=compare(left,right);del left,right
    boundary_at={'preclip':'preclip_gradients','postclip':'postclip_gradients',
        'before_optimizer':'before_optimizer','after_optimizer':'after_optimizer'}
    for event in report['events']:
        if not event['exact']:mark(event['stage']+':'+str(event['offset']),event['different_fields'][0])
        boundary=boundary_at.get(event['stage'])
        if boundary and not report['boundaries'][boundary]['all_exact']:mark(event['stage'],boundary)
    dump_json(output,report);return report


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

def validate_review(review,output,failed_run,hashes):
    if review.get('kind')!='explicit_pilot10_microtrace_diagnostic_review':raise ValueError('New microtrace review required')
    common=copy.deepcopy(review);common['kind']='explicit_pilot10_replay_diagnostic_review'
    prior.validate_review(common,output,failed_run,hashes)
    for key in ['prior_diagnostic_run_sha256','prior_diagnostic_receipt_sha256']:
        value=review.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Prior completed diagnostic SHA required')
    for key in ['prior_diagnostic','prior_diagnostic_receipt']:
        if not isinstance(review.get(key),str) or not Path(review[key]).is_absolute():raise ValueError('Explicit predecessor path required')
    if Path(review['prior_diagnostic']).resolve()==output.resolve():raise ValueError('New ID must differ from completed diagnostic')


def verify_predecessor(review,failed_run):
    path=Path(review['prior_diagnostic']).resolve();receipt_path=Path(review['prior_diagnostic_receipt']).resolve()
    if not path.is_relative_to(ROOT/'artifacts/diagnostics') or not receipt_path.is_relative_to(ROOT/'artifacts/queues'):
        raise ValueError('Owned prior diagnostic/receipt required')
    if sha256(path/'run.json')!=review['prior_diagnostic_run_sha256'] or sha256(receipt_path)!=review['prior_diagnostic_receipt_sha256']:
        raise ValueError('Prior diagnostic run/receipt SHA differs')
    r=json.loads((path/'run.json').read_text());receipt=json.loads(receipt_path.read_text())
    if (r.get('kind')!='pilot10_sft_replay_diagnostic' or r.get('status')!='diagnostic_completed'
            or r.get('diagnosis')!='replay_difference' or r.get('source_experiment_id')!=failed_run.name
            or r.get('source_inputs_sha256',{}).get(str(failed_run/'run.json'))!=review['failed_run_sha256']
            or r.get('release_gate') is not False or r.get('sft_release_allowed') is not False):
        raise ValueError('Completed same-failure diagnostic required')
    required=dict(kind='explicit_diagnostic_completion_receipt',status='completed_with_replay_difference',
        experiment_id=r['experiment_id'],exit_code=0,no_matching_process_after_exit=True,
        manifest_path=str(path/'run.json'),manifest_sha256=review['prior_diagnostic_run_sha256'],
        git_revision=r['git_revision'],release_gate=False,sft_release_allowed=False,automatic_retry_allowed=False)
    if any(type(receipt.get(k)) is not type(v) or receipt[k]!=v for k,v in required.items()):raise ValueError('Prior exit receipt contract differs')
    reject_live_producer(path)
    checked={}
    for name in ['immediate_restore_comparison.json','replay_adapter_comparison.json','replay_all_state_comparison.json']:
        h=sha256(path/name)
        if r.get('evidence_files_sha256',{}).get(name)!=h:raise ValueError('Prior comparison SHA differs')
        checked[str(path/name)]=h
    for name,h in r['source_code_sha256'].items():
        if (sha256(ROOT/name)!=h or hashlib.sha256(subprocess.check_output(
                ['git','show',r['git_revision']+':'+name],cwd=ROOT)).hexdigest()!=h):raise ValueError('Prior diagnostic source changed')
    return dict(run_sha256=review['prior_diagnostic_run_sha256'],receipt_sha256=review['prior_diagnostic_receipt_sha256'],
        comparison_files_sha256=checked,prior_tensor_states_loaded=False)


def execute(a,record,review):
    record['prior_diagnostic_binding']=verify_predecessor(review,a.failed_run)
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

    verify_predecessor(review,a.failed_run)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--failed-run',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve();a.failed_run=a.failed_run.resolve();a.review=a.review.resolve()
    if (a.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu)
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
        r=dict(kind='pilot10_sft_microtrace_diagnostic',status='running',experiment_id=a.output.name,output=str(a.output),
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
