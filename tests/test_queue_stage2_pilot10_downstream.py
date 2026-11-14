"""Scheduler-only synthetic contracts; real parsers, proc, flock and gated child.
No production population, 1.7B/CUDA training or quality results are simulated as real.
"""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from htp_reproduction import queue_stage2_pilot10_downstream as q
from test_queue_stage2_pilot10_cpu import completed as upstream_completed,put,proc_entry


def setup_upstream(root):
    for j in q.upstream.jobs(root):upstream_completed(j)
    for j in q.jobs(root):
        p=q.manifest_path(j['preflight']);r=q.read(p)
        for k in q.SFT_CONTRACT:r.setdefault(k,{'synthetic':k})
        put(p,r)
        receipt=Path(j['preflight']['queue'])/'completion_receipt.json'
        d=q.read(receipt);d['manifest_sha256']=q.sha256(p);put(receipt,d)


def record(j):
    s=j['stage'];n=q.COUNTS[j['city']]['train'];v=q.COUNTS[j['city']]['validation']
    pre=q.read(q.manifest_path(j['preflight']))
    r=dict(kind=q.KINDS[s],status='passed' if s=='terminal' else 'completed',city=j['city'],variant=j['variant'],
        task=j['task'],seed=42,full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        actual_budget_matched=False,population_policy=q.POLICY,data_fraction=.1,model_provenance=pre['model_provenance'],
        git_revision='fixture',source_code_sha256={'src/htp_reproduction/common.py':q.sha256(q.ROOT/'src/htp_reproduction/common.py')},
        command=q.command(j,2 if j['resource']=='gpu' else None),expected_inputs=q.expected_inputs(j),
        cap_populations=j['cap_populations'],split='validation')
    if s in ['engineering','sft']:
        r.update({k:pre[k] for k in q.SFT_CONTRACT})
        r.update(experiment_id=j['experiment_id'],output=j['output'],corpus=j['corpus'],verification=j['verification'],
            tokenizer_run=j['tokenizer'],selected_train_rows=n,task_counts=q.COUNTS[j['city']])
        if s=='engineering':r.update(mode='engineering',optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,
            all_selected_training_completed=False,checkpoint_replay={'passed':True},real_gpu_loss_equivalence={'dense':1.,'answer_only':1.},
            new_parameter_max_updates={'trainable_tokens_delta':.1})
        else:r.update(mode='full',optimizer_steps=2*((n+63)//64),completed_epochs=2,all_selected_training_completed=True,
            engineering_only=False,epochs=[dict(samples=n,unique_rows=n)]*2,
            engineering_gate=dict(path=j['engineering'],run_sha256=q.sha256(Path(j['engineering'])/'run.json'),passed=True))
    elif s=='terminal':r.update(sft_run=j['sft_run'],source_run_sha256=q.sha256(Path(j['sft_run'])/'run.json'),
        device='cpu',cpu_threads=1,synthetic_probe_only=True,
        training_audit=dict(verified_updates=2*((n+63)//64),selected_unique_sample_visits=2*n,
            all_step_and_epoch_traj_id_orders_verified=True,final_adapter_equals_epoch2=True,optimizer_layout_verified=True),
        synthetic_probe={'finite_logits':True})
    elif s=='inference':r.update(sft_run=j['sft_run'],verification=j['sft_verification'],
        source_sft_run_sha256=q.sha256(Path(j['sft_run'])/'run.json'),terminal_verification_sha256=q.sha256(j['sft_verification']),
        requested_unique_samples=v,completed_samples=v,selected_unique_coverage=True,batch_size=16)
    else:
        r.update(inference_run=j['inference_run'],source_inference_run_sha256=q.sha256(Path(j['inference_run'])/'run.json'),
            device='cpu',cpu_threads=1,prediction_audit={'synthetic':True})
        if s=='decode':r.update(sft_run=j['sft_run'],verification=j['sft_verification'],requested_unique_samples=v,
            completed_samples=v,selected_unique_coverage=True,normalization_fit_scope='selected TRAIN only',decoder_batch_size=1)
        else:
            r['selected_unique_coverage']=v
            if s=='generation_eval':r.update(decode_run=j['decode_run'],source_decode_run_sha256=q.sha256(Path(j['decode_run'])/'run.json'),
                decoded_audit={'emitted_support_and_accounting_verified':True},metrics={'requested_samples':v})
    return r


def completed(j):
    r=record(j);put(q.manifest_path(j),r)
    put(Path(j['queue'])/'completion_receipt.json',dict(job=j,command=r['command'],gpu=2 if j['resource']=='gpu' else None,
        status='completed',exit_code=0,manifest_sha256=q.sha256(q.manifest_path(j)),
        no_matching_process_after_exit=True,worker_git_revision='fixture'))
    return r


def state():return dict(launches=[],completed=[],source_code_sha256={
    'src/htp_reproduction/common.py':q.sha256(q.ROOT/'src/htp_reproduction/common.py')})


def test_plan_66_separate_from_cpu_jobs(tmp_path):
    todo=q.jobs(tmp_path)
    assert len(todo)==66 and Counter(j['resource'] for j in todo)==dict(gpu=36,cpu=30)
    assert Counter(j['stage'] for j in todo)==dict(engineering=12,sft=12,terminal=12,inference=12,decode=6,generation_eval=6,destination_eval=6)
    assert not ({j['output'] for j in todo}&{j['output'] for j in q.upstream.jobs(tmp_path)})
    prior=set()
    for j in todo:
        assert set(j['dependencies'])<=prior;prior.add(j['experiment_id'])
        assert 'pilot10' in j['experiment_id'] and j['experiment_id'].endswith('attempt1')
        c=q.command(j,2 if j['resource']=='gpu' else None)
        assert ('--matching' in c)==(j['task']=='destination')
        if '--split' in c:assert c[c.index('--split')+1]=='validation'
        if j['stage']=='sft':assert c[c.index('--engineering-run')+1]==j['engineering']
        if j['stage'] not in ['engineering','sft','terminal']:
            assert c[c.index('--verification')+1]==j['sft_verification']
            assert c[c.index('--task-verification')+1]==j['verification']


@pytest.mark.parametrize('position',range(11))
def test_real_cli_parsing_without_worker_execution(position,tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[position];c=q.command(j,2 if j['resource']=='gpu' else None);mod=importlib.import_module(c[5])
    original=argparse.ArgumentParser.parse_args
    class Parsed(Exception):pass
    def parse(parser,*a,**kw):
        ns=original(parser,*a,**kw)
        assert ns.city==j['city'] and ns.variant==j['variant'] and ns.task==j['task'] and ns.output==Path(j['output'])
        if j['stage'] not in ['engineering','sft','terminal']:
            assert ns.verification==Path(j['sft_verification']) and ns.task_verification==Path(j['verification'])
        raise Parsed
    monkeypatch.setattr(sys,'argv',[c[5],*c[6:]]);monkeypatch.setattr(argparse.ArgumentParser,'parse_args',parse)
    with pytest.raises(Parsed):mod.main()
    assert not Path(j['output']).exists()


def test_lightweight_import_and_complete_worker_source_closure():
    paths=set(q.source_paths())
    for module in set(q.MODULES.values()):
        mod=importlib.import_module(module);assert set(mod.SOURCES)<=paths
    assert set(q.upstream.source_paths())<=paths
    subprocess.run([sys.executable,'-c',
        "import sys;from htp_reproduction.queue_stage2_pilot10_downstream import source_paths;source_paths();assert 'torch' not in sys.modules"],check=True)


def test_all_66_contracts_receipts_and_corruption(tmp_path):
    setup_upstream(tmp_path)
    for j in q.jobs(tmp_path):
        r=completed(j);assert q.receipt_valid(j)
        for field,val in [('city','wrong'),('seed',43),('status','running'),('command',[]),('full_dispatch_allowed',True),('test_dispatch_allowed',True)]:
            b=deepcopy(r);b[field]=val
            with pytest.raises((ValueError,KeyError)):q.result_contract(j,b,r['command'])
        b=deepcopy(r);b['model_provenance']['training_run']='old-full-model'
        with pytest.raises(ValueError):q.result_contract(j,b,r['command'])
        if j['stage'] not in ['engineering','sft']:
            b=deepcopy(r);b['expected_inputs']['verification']='wrong-task-terminal'
            with pytest.raises(ValueError):q.result_contract(j,b,r['command'])
        if j['stage']=='inference':
            b=deepcopy(r);b['completed_samples']-=1
            with pytest.raises(ValueError):q.result_contract(j,b,r['command'])
        put(q.manifest_path(j),dict(r,git_revision='tamper'))
        with pytest.raises(ValueError):q.receipt_valid(j)
        put(q.manifest_path(j),r)


def test_dependency_chain_and_no_json_only_promotion(tmp_path):
    todo=q.jobs(tmp_path);j=todo[0];by_id={x['experiment_id']:x for x in todo}
    assert not q.ready(j,by_id,[])[0]
    setup_upstream(tmp_path);assert q.ready(j,by_id,[])[0]
    pre=j['preflight'];receipt=Path(pre['queue'])/'completion_receipt.json';receipt.unlink()
    with pytest.raises(RuntimeError,match='orphan'):q.ready(j,by_id,[])
    assert not q.ready(j,by_id,[dict(output=pre['output'])])[0]
    r=q.read(q.manifest_path(pre));r['status']='failed';put(q.manifest_path(pre),r)
    with pytest.raises(RuntimeError,match='failed'):q.ready(j,by_id,[])


def test_upstream_failure_stops_even_unrelated_group(tmp_path):
    j=q.jobs(tmp_path)[0];setup_upstream(tmp_path)
    put(tmp_path/'artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt2/runtime/state.json',{'status':'stopped_requires_review'})
    with pytest.raises(RuntimeError,match='Upstream CPU queue'):q.ready(j,{},[])


def test_historical_or_orphan_never_relaunch(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];monkeypatch.setattr(q,'processes',lambda *a:[])
    for p in [Path(j['output'].replace('attempt1','attempt7')),Path(j['queue'])]:
        p.mkdir(parents=True)
        with pytest.raises(RuntimeError,match='Historical|partial'):q.cycle([j],{},state(),tmp_path)
        p.rmdir()


def test_gpu_thresholds_and_real_argv_reservations(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];monkeypatch.setattr(q,'ready',lambda *a:(True,'ready'))
    live=[dict(module='htp_reproduction.stage2_pilot10_train',argv=['--gpu','2'],output='else',cwd=str(tmp_path))]
    monkeypatch.setattr(q,'processes',lambda *a:live)
    monkeypatch.setattr(q,'gpu_snapshot',lambda:[(0,101,0),(1,0,2),(2,0,0),(3,100,1)])
    seen=[];monkeypatch.setattr(q,'launch',lambda j,g,*a:seen.append(g));q.cycle([j],{},state(),tmp_path)
    assert seen==[3]
    with pytest.raises(ValueError):q.reserved_gpus([dict(argv=['--gpu','unknown'])])


def test_proc_controller_visibility_without_blocking_existing_cpu(tmp_path):
    root=tmp_path/'root';root.mkdir();proc=tmp_path/'proc';proc.mkdir();out=root/'artifacts/queues/control/runtime'
    out.mkdir(parents=True)
    proc_entry(proc,out.parent,11,['uv','run','--project',str(root),'python','-m',q.MODULE,'--output',str(out)])
    proc_entry(proc,out,12,['python','-m',q.MODULE,'--output',str(out)])
    proc_entry(proc,root,13,['python','-m',q.MODULES['terminal'],'--output',str(root/'terminal.json')])
    live=q.processes(root,proc)
    assert {x['pid'] for x in live}=={11,12,13}
    assert {x['pid'] for x in q.cpu_blockers(live)}=={13}
    assert {x['pid'] for x in q.upstream.cpu_blockers(q.upstream.processes(root,proc))}=={13}


def test_gpu_gate_releases_launcher_lock_before_worker(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];monkeypatch.setattr(q,'revision',lambda:'fixture')
    monkeypatch.setattr(q,'ready',lambda *a:(True,'ready'));monkeypatch.setattr(q,'processes',lambda *a:[])
    monkeypatch.setattr(q,'idle',lambda g:[1,0])
    marker=tmp_path/'child_lock_acquired';lock=tmp_path/'artifacts/gpu_locks/gpu_2.lock'
    worker="import fcntl,pathlib;h=open("+repr(str(lock))+",'a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);pathlib.Path("+repr(str(marker))+").write_text('ok')"
    monkeypatch.setattr(q,'command',lambda *a:[sys.executable,'-c',worker])
    s=state();children={};q.launch(j,2,{j['experiment_id']:j},s,children,tmp_path)
    child=children[j['output']]['child'];assert child.wait(timeout=5)==0
    assert marker.read_text()=='ok' and s['launches'][0]['gpu']==2
    assert s['launches'][0]['launch_command'][:2]==['/bin/sh','-c']


def test_cpu_shared_flock_and_actual_process_barrier(tmp_path,monkeypatch):
    setup_upstream(tmp_path);j=q.jobs(tmp_path)[2]
    for dep in q.jobs(tmp_path)[:2]:completed(dep)
    monkeypatch.setattr(q,'revision',lambda:'fixture');monkeypatch.setattr(q,'processes',lambda *a:[])
    real=subprocess.Popen
    monkeypatch.setattr(q.subprocess,'Popen',lambda cmd,**kw:real([sys.executable,'-c','pass'],**kw))
    children={};s=state();q.launch(j,None,{x['experiment_id']:x for x in q.jobs(tmp_path)},s,children,tmp_path)
    slot=tmp_path/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    with slot.open('a') as h:
        with pytest.raises(BlockingIOError):fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    children[j['output']]['child'].wait(timeout=5);r=record(j);put(q.manifest_path(j),r)
    q.collect(children,[dict(output=j['output'])],s);assert children
    q.collect(children,[],s);assert not children and q.receipt_valid(j)
    with slot.open('a') as h:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)


@pytest.mark.parametrize('failure',['exit','bad_identity','git'])
def test_failed_child_never_receipted(failure,tmp_path):
    setup_upstream(tmp_path);j=q.jobs(tmp_path)[0];r=record(j)
    if failure=='bad_identity':r['city']='else'
    if failure=='git':r['git_revision']='else'
    put(q.manifest_path(j),r)
    children={j['output']:dict(job=j,gpu=2,slot=None,launch=dict(command=r['command'],git_revision='fixture'),
        child=SimpleNamespace(poll=lambda:7 if failure=='exit' else 0))}
    with pytest.raises((RuntimeError,ValueError)):q.collect(children,[],state())
    assert not Path(j['queue'],'completion_receipt.json').exists()


def test_dirty_before_intent_waits_but_spawn_failure_is_durable(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];monkeypatch.setattr(q,'ready',lambda *a:(True,'ready'))
    monkeypatch.setattr(q,'processes',lambda *a:[]);monkeypatch.setattr(q,'gpu_snapshot',lambda:[(2,0,0)])
    def dirty():raise RuntimeError('Commit first')
    monkeypatch.setattr(q,'revision',dirty);s=state();q.cycle([j],{},s,tmp_path)
    assert not q.history(j) and s['last_wait_reason']=='Commit first'
    monkeypatch.setattr(q,'revision',lambda:'fixture')
    def fail(*a,**k):raise RuntimeError('spawn failure')
    monkeypatch.setattr(q.subprocess,'Popen',fail)
    with pytest.raises(RuntimeError,match='spawn'):q.cycle([j],{},state(),tmp_path)
    assert Path(j['queue'],'launch.json').exists()
    with pytest.raises(RuntimeError,match='Historical|partial'):q.cycle([j],{},state(),tmp_path)



def test_real_tiny_sft_terminal_is_consumed_by_queue_contract(tmp_path,monkeypatch):
    from test_stage2_pilot10_sft_source import completed_fixture
    from htp_reproduction.verify_stage2_pilot10_sft import verify
    path,inputs,trained,model,saved,vocab=completed_fixture(tmp_path,monkeypatch)
    a=SimpleNamespace(sft_run=path,city='porto',variant='E3-c',task='given_route',
        tokenizer=inputs['tokenizer_run'],manifest=inputs['population_manifest'],encoded=inputs['encoded'],
        corpus=inputs['corpus'],verification=inputs['verification'],matching=None,labels=None)
    r=dict(kind=q.KINDS['terminal'],status='passed',device='cpu',cpu_threads=1)
    verify(a,r)  # Actual tiny-Qwen65 rows, two64+1 epochs, saved tensors, CPU forward/cache.
    j=next(j for j in q.jobs(tmp_path) if j['city']=='porto' and j['task']=='given_route' and j['stage']=='terminal')
    for key,attr in [('tokenizer','tokenizer'),('manifest','manifest'),('encoded','encoded'),('corpus','corpus'),('verification','verification')]:
        j[key]=str(getattr(a,attr))
    j['sft_run']=str(path)
    monkeypatch.setattr(q,'COUNTS',dict(q.COUNTS,porto=dict(train=65,validation=3)))
    # Only the upstream production RQ/count attestation is fixture metadata.
    r['model_provenance']=dict(kind='authenticated_pilot10_tokenizer',city='porto',variant='E3-c',
        training_run=j['tokenizer'],population_manifest=j['manifest'],policy=q.POLICY,
        counts=q.COUNTS['porto'],epochs_verified=100,optimizer_steps=2600)
    r['command']=q.command(j);q.result_contract(j,r,r['command'])
    assert r['training_audit']['verified_updates']==4 and r['training_audit']['selected_unique_sample_visits']==130
    r['training_audit']['optimizer_layout_verified']=False
    with pytest.raises(ValueError):q.result_contract(j,r,r['command'])


@pytest.mark.parametrize('task',['given_route','destination'])
def test_real_tiny_raw_predictions_are_consumed_by_queue_contract(task,tmp_path,monkeypatch):
    from test_stage2_pilot10_inference import prediction_fixture
    from htp_reproduction.stage2_pilot10_prediction_source import Pilot10PredictionSource
    path,r,kwargs,model,population,tokenizer=prediction_fixture(tmp_path,monkeypatch,task,17)
    source=Pilot10PredictionSource(path,**kwargs);list(source.chunks());assert source.audit['rows']==17
    j=next(j for j in q.jobs(tmp_path) if j['city']=='porto' and j['task']==task and j['stage']=='inference')
    inputs=kwargs['inputs']
    for key,field in [('tokenizer','tokenizer_run'),('manifest','population_manifest'),('encoded','encoded'),
                      ('corpus','corpus'),('verification','verification'),('matching','matching'),('labels','labels')]:
        j[key]=inputs[field]
    j.update(sft_run=str(kwargs['sft_run']),sft_verification=str(kwargs['sft_verification']),
        cap_populations=kwargs['cap_populations'])
    monkeypatch.setattr(q,'COUNTS',dict(q.COUNTS,porto=dict(train=65,validation=17)))
    r['model_provenance']=dict(kind='authenticated_pilot10_tokenizer',city='porto',variant='E3-c',
        training_run=j['tokenizer'],population_manifest=j['manifest'],policy=q.POLICY,
        counts=q.COUNTS['porto'],epochs_verified=100,optimizer_steps=2600)
    r['command']=q.command(j,2);q.result_contract(j,r,r['command'])
    r['completed_samples']=16
    with pytest.raises(ValueError):q.result_contract(j,r,r['command'])



def test_missing_file_behind_existing_receipt_stops(tmp_path):
    setup_upstream(tmp_path);j=q.jobs(tmp_path)[0]
    q.manifest_path(j['preflight']).unlink()
    with pytest.raises(RuntimeError,match='Invalid dependency'):
        q.ready(j,{},[])
