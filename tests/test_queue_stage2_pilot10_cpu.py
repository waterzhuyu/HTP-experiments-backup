"""Scheduler contracts: synthetic manifests, real CLI parsers/proc/flock/subprocess.
No production model authentication, data export or GPU worker is substituted as a result.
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
from types import SimpleNamespace

import pytest
from htp_reproduction import queue_stage2_pilot10_cpu as q


def put(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record))


def training(j):
    put(Path(j['manifest'])/'run.json',{'fixture':True})
    r=dict(kind='stage2_pilot10_tokenizer_training',status='completed',experiment_id=Path(j['tokenizer']).name,
        output=j['tokenizer'],city=j['city'],variant=j['variant'],seed=42,population_policy=q.POLICY,data_fraction=.1,
        epochs=100,completed_epochs=100,training_dataset_rows=q.COUNTS[j['city']]['train'],
        pilot_train_population_verified=q.COUNTS[j['city']]['train'],optimizer_steps=2600,expected_optimizer_steps=2600,
        population_manifest=j['manifest'],population_manifest_sha256=q.sha256(Path(j['manifest'])/'run.json'),
        full_dispatch_allowed=False,test_dispatch_allowed=False)
    put(Path(j['tokenizer'])/'run.json',r);(Path(j['tokenizer'])/'model.pt').write_bytes(b'not a model: readiness only')
    return r


def result(j):
    stage=j['stage'];counts=q.COUNTS[j['city']]
    proof=dict(kind='authenticated_pilot10_tokenizer',city=j['city'],variant=j['variant'],training_run=j['tokenizer'],
        population_manifest=j['manifest'],policy=q.POLICY,counts=counts,epochs_verified=100,optimizer_steps=2600)
    r=dict(kind=q.KINDS[stage],status='passed' if stage in ['model','encoding_check','task_check'] else 'completed',
        city=j['city'],variant=j['variant'],command=q.command(j),full_dispatch_allowed=False,test_dispatch_allowed=False,
        git_revision='fixture-git',provenance=proof,model_provenance=proof,seed=42,population_policy=q.POLICY,data_fraction=.1,
        population_manifest=j['manifest'])
    if stage=='model':r.update(tokenizer=j['tokenizer'],device='cpu',threads=1)
    if stage in ['encode','task']:
        r.update(experiment_id=Path(j['output']).name,counts=counts,selected_unique_coverage=sum(counts.values()),
            splits={s:dict(status='completed',selected_unique_coverage=True,summary={'samples':n},samples=n) for s,n in counts.items()})
    if stage in ['encode','encoding_check']:r['view']=j['view']
    if stage=='encoding_check':r.update(encoded=j['encoded'],counts=counts,encoded_manifest_sha256=q.sha256(Path(j['encoded'])/'run.json'))
    if stage=='task':r.update(task=j['task'],encoded_artifact=j['encoded'],tokenizer_run=j['tokenizer'])
    if stage=='task_check':
        cr=q.read(Path(j['corpus'])/'run.json')
        r.update(task=j['task'],corpus=j['corpus'],counts=counts,selected_unique_coverage=sum(counts.values()),
            source_experiment_id=cr['experiment_id'],source_git_revision=cr['git_revision'],source_run_sha256=q.sha256(Path(j['corpus'])/'run.json'),
            splits={s:dict(rows=n,selected_unique_coverage=True,all_text_and_tokens_rebuilt=True,all_answer_boundaries_verified=True) for s,n in counts.items()})
    if stage=='preflight':r.update(task=j['task'],mode='preflight',selected_train_rows=counts['train'],task_counts=counts,
        corpus=j['corpus'],verification=j['verification'],tokenizer_run=j['tokenizer'],
        source_task_run_sha256=q.sha256(Path(j['corpus'])/'run.json'),terminal_verification_sha256=q.sha256(j['verification']))
    return r


def completed(j):
    r=result(j);put(q.manifest_path(j),r)
    put(Path(j['queue'])/'completion_receipt.json',dict(job=j,command=q.command(j),status='completed',exit_code=0,
        manifest_sha256=q.sha256(q.manifest_path(j)),no_matching_process_after_exit=True,worker_git_revision='fixture-git'))
    return r


def state():return dict(launches=[],completed=[])


def test_plan_scope_and_dependencies(tmp_path):
    todo=q.jobs(tmp_path);assert len(todo)==66
    assert Counter(j['stage'] for j in todo)==dict(model=6,encode=12,encoding_check=12,task=12,task_check=12,preflight=12)
    assert len({j['output'] for j in todo})==66
    prior=set()
    for j in todo:
        assert set(j['dependencies'])<=prior;prior.add(j['experiment_id'])
        assert j['tokenizer'].endswith('attempt2' if j['variant']=='E3-c' else 'attempt1')
        c=q.command(j);assert '--gpu' not in c and '--engineering-run' not in c and '--split' not in c
        assert ('--matching' in c)==(j.get('task')=='destination')
        assert ('--labels' in c)==(j.get('task')=='destination' and j['stage'] in ['task','task_check','preflight'])
        if '--mode' in c:assert c[c.index('--mode')+1]=='preflight'
        assert 'pilot10' in j['experiment_id']


@pytest.mark.parametrize('position',range(11))
def test_real_cli_parsers_without_worker_execution(position,tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[position];c=q.command(j)
    mod=importlib.import_module(c[5]);original=argparse.ArgumentParser.parse_args
    class Parsed(Exception):pass
    def parse(parser,*args,**kwargs):
        ns=original(parser,*args,**kwargs)
        assert ns.city==j['city'] and ns.variant==j['variant'] and ns.output==Path(j['output'])
        if hasattr(ns,'gpu'):assert ns.gpu is None and ns.mode=='preflight'
        raise Parsed
    monkeypatch.setattr(sys,'argv',[c[5],*c[6:]])
    monkeypatch.setattr(argparse.ArgumentParser,'parse_args',parse)
    with pytest.raises(Parsed):mod.main()
    assert not Path(j['output']).exists()


def test_waiting_import_has_no_torch_and_complete_source_closure():
    paths=q.source_paths();assert len(paths)>30
    assert 'src/htp_reproduction/stage2_pilot10_train.py' in paths
    for n in ['stage2_pilot10_encode_run','stage2_pilot10_encoded_source','stage2_pilot10_task_corpus','verify_stage2_pilot10_task_corpus','stage2_pilot10_sft_run']:
        mod=importlib.import_module('htp_reproduction.'+n)
        assert set(mod.SOURCES)<=set(paths)
    subprocess.run([sys.executable,'-c',"import sys;from htp_reproduction.queue_stage2_pilot10_cpu import source_paths;source_paths();assert 'torch' not in sys.modules"],check=True)


@pytest.mark.parametrize('field,value',[('completed_epochs',99),('seed',43),('city','porto'),('variant','E3-a'),
    ('population_policy','old_full'),('training_dataset_rows',516534),('optimizer_steps',2599),
    ('full_dispatch_allowed',True),('test_dispatch_allowed',True),('status','failed'),('status','cancelled'),('status','running')])
def test_readiness_rejects_incomplete_or_wrong_training(field,value,tmp_path):
    j=q.jobs(tmp_path)[0];r=training(j);r[field]=value;put(Path(j['tokenizer'])/'run.json',r)
    ok,reason=q.ready(j,{},[]);assert not ok and reason.startswith('invalid_dependency_requires_review')


def test_missing_waits_completed_still_live_waits_and_manifest_changed_rejects(tmp_path):
    j=q.jobs(tmp_path)[0]
    assert q.ready(j,{},[])[1].startswith('waiting_dependency')
    training(j);assert q.ready(j,{},[])[0]
    assert q.ready(j,{},[dict(output=j['tokenizer'])])[1]=='waiting_actual_tokenizer_process_exit'
    put(Path(j['manifest'])/'run.json',{'tampered':True})
    assert q.ready(j,{},[])[1].startswith('invalid_dependency_requires_review')


def test_all_66_receipts_and_corruption(tmp_path):
    todo=q.jobs(tmp_path)
    for j in todo:
        r=completed(j);assert q.receipt_valid(j)
        for field,value in [('city','wrong'),('command',[]),('status','running'),('test_dispatch_allowed',True)]:
            bad=deepcopy(r);bad[field]=value
            with pytest.raises(ValueError):q.result_contract(j,bad)
        bad=deepcopy(r);bad['provenance' if j['stage']=='model' else 'model_provenance']['training_run']='full-data-model'
        with pytest.raises(ValueError):q.result_contract(j,bad)
        put(q.manifest_path(j),dict(r,git_revision='tamper'))
        with pytest.raises(ValueError):q.receipt_valid(j)
        put(q.manifest_path(j),r)


def test_orphan_and_any_prior_attempt_stop(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];monkeypatch.setattr(q,'processes',lambda *a:[])
    old=Path(j['output'].replace('attempt1','attempt9'));put(old,{})
    with pytest.raises(RuntimeError,match='historical'):q.cycle([j],{},state(),tmp_path)
    old.unlink();Path(j['queue']).mkdir(parents=True)
    with pytest.raises(RuntimeError,match='partial'):q.cycle([j],{},state(),tmp_path)


def test_receipt_completed_not_relaunched(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];completed(j);monkeypatch.setattr(q,'processes',lambda *a:[])
    monkeypatch.setattr(q,'launch',lambda *a:pytest.fail('must not relaunch'))
    s=state();q.cycle([j],{},s,tmp_path);assert s['status']=='completed'


def proc_entry(proc,root,pid,argv,state='S'):
    p=proc/str(pid);p.mkdir(parents=True);(p/'cwd').symlink_to(root,target_is_directory=True)
    (p/'cmdline').write_bytes(b'\0'.join(v.encode() for v in argv)+b'\0')
    fields=[state,'77',*(['0']*17),'123456'];(p/'stat').write_text(str(pid)+' (name with ) parenthesis) '+' '.join(fields))


def test_actual_proc_structure_and_unknown_cpu_conservative(tmp_path):
    root=tmp_path/'workspace';root.mkdir();proc=tmp_path/'proc';proc.mkdir()
    proc_entry(proc,root,11,['python','-m','htp_reproduction.stage2_pilot10_train','--gpu','0','--output','artifacts/runs/x'])
    proc_entry(proc,root,12,['python','unknown_cpu.py'])
    proc_entry(proc,root,13,['python','-m'])
    proc_entry(proc,root,14,['python','zombie.py'],state='Z')
    live=q.processes(root,proc);assert len(live)==3
    train=next(p for p in live if p['pid']==11)
    assert train['ppid']==77 and train['start_ticks']==123456 and train['output']==str(root/'artifacts/runs/x')
    assert {p['pid'] for p in q.cpu_blockers(live)}=={12,13}
    assert q.cpu_blockers([dict(module='htp_reproduction.stage2_pilot10_sft_run',argv=['--mode'])])


def test_unknown_cpu_and_live_worker_prevent_launch(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];training(j)
    monkeypatch.setattr(q,'processes',lambda *a:[dict(module=None,output=None,argv=['python','unknown.py'])])
    monkeypatch.setattr(q,'launch',lambda *a:pytest.fail('unknown CPU must block'))
    s=state();q.cycle([j],{},s,tmp_path);assert s['cpu_blockers'] and not s['launches']


def test_launch_real_subprocess_lock_and_collection(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];training(j);monkeypatch.setattr(q,'processes',lambda *a:[])
    monkeypatch.setattr(q,'revision',lambda:'fixture-git')
    real_popen=subprocess.Popen
    def popen(cmd,**kw):
        assert cmd==q.command(j) and kw['env']['CUDA_VISIBLE_DEVICES']=='' and kw['env']['OMP_NUM_THREADS']=='1'
        # Real child lifecycle without running any production worker.
        return real_popen([sys.executable,'-c','pass'],**kw)
    monkeypatch.setattr(q.subprocess,'Popen',popen)
    s=state();children={};q.launch(j,{j['experiment_id']:j},s,children,tmp_path)
    assert len(s['launches'])==1 and len(children)==1 and Path(j['queue'],'launch.json').is_file()
    lock=tmp_path/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    with lock.open('a') as h:
        with pytest.raises(BlockingIOError):fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    child=children[j['output']]['child'];child.wait(timeout=5);put(q.manifest_path(j),result(j))
    q.collect(children,[dict(output=j['output'])],s);assert children and not Path(j['queue'],'completion_receipt.json').exists()
    q.collect(children,[],s);assert not children and q.receipt_valid(j)
    with lock.open('a') as h:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)


@pytest.mark.parametrize('failure',['nonzero','malformed','git_changed'])
def test_failed_child_never_receipted_or_retried(failure,tmp_path):
    j=q.jobs(tmp_path)[0];Path(j['queue']).mkdir(parents=True)
    r=result(j)
    if failure=='malformed':r['city']='wrong'
    if failure=='git_changed':r['git_revision']='new-git'
    put(q.manifest_path(j),r)
    slot=(tmp_path/'slot').open('a');children={j['output']:dict(job=j,slot=slot,launch={'git_revision':'fixture-git'},
        child=SimpleNamespace(poll=lambda:7 if failure=='nonzero' else 0))}
    try:
        with pytest.raises((ValueError,RuntimeError)):q.collect(children,[],state())
        assert not Path(j['queue'],'completion_receipt.json').exists()
    finally:slot.close()


def test_dirty_git_wait_before_any_launch_evidence(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];training(j);monkeypatch.setattr(q,'processes',lambda *a:[])
    def dirty():raise RuntimeError('Commit changes before reporting an experimental run')
    monkeypatch.setattr(q,'revision',dirty)
    s=state();q.cycle([j],{},s,tmp_path)
    assert not q.history(j) and not s['launches'] and 'Commit' in s['last_wait_reason']


def test_failed_spawn_leaves_intent_and_stops(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];training(j);monkeypatch.setattr(q,'processes',lambda *a:[])
    monkeypatch.setattr(q,'revision',lambda:'fixture-git')
    def fail(*a,**k):raise RuntimeError('spawn failure')
    monkeypatch.setattr(q.subprocess,'Popen',fail)
    with pytest.raises(RuntimeError,match='spawn'):q.cycle([j],{},state(),tmp_path)
    assert Path(j['queue'],'launch.json').is_file()
    with pytest.raises(RuntimeError,match='partial'):q.cycle([j],{},state(),tmp_path)

# Consume actual 3-trip task producer/verifier outputs, with upstream production
# model/population/FMM/Git auth replaced by the existing explicit synthetic fixture.
from test_stage2_pilot10_encoding import models

@pytest.mark.parametrize('task',['given_route','destination'])
def test_real_task_records_consumed_by_scheduler_contract(tmp_path,models,monkeypatch,task):
    from test_stage2_pilot10_task_corpus import build
    from htp_reproduction import verify_stage2_pilot10_task_corpus as verifier
    j=next(j for j in q.jobs(tmp_path) if j['stage']=='task' and j['city']=='porto' and j['task']==task)
    j.update(tokenizer=str(tmp_path/'artifacts/model'),manifest=str(tmp_path/'artifacts/population'),
        encoded=str(tmp_path/'artifacts/export'),output=str(tmp_path/'artifacts/task'),corpus=str(tmp_path/'artifacts/task'),
        experiment_id='task',matching=str(tmp_path/'artifacts/matching') if task=='destination' else None,
        labels=str(tmp_path/'artifacts/labels') if task=='destination' else None)
    monkeypatch.setattr(sys,'argv',[q.MODULES['task'],*q.command(j)[6:]])
    a,r,fresh,proof=build(tmp_path,models,monkeypatch,task)
    monkeypatch.setitem(q.COUNTS,'porto',{'train':2,'validation':1})
    proof.update(training_run=j['tokenizer'],policy=q.POLICY,counts=q.COUNTS['porto'],epochs_verified=100,optimizer_steps=2600)
    r['model_provenance']=proof;put(a.encoded/'run.json',dict(q.read(a.encoded/'run.json'),model_provenance=proof))
    # SHA-refresh is only synthetic fixture setup, not production mutation.
    r['source_sha256'][str(a.encoded/'run.json')]=q.sha256(a.encoded/'run.json')
    put(a.corpus/'run.json',r)
    q.result_contract(j,r)
    check=dict(j,stage='task_check',output=str(a.output))
    record=dict(kind=q.KINDS['task_check'],status='passed',city=a.city,variant=a.variant,task=a.task,
        corpus=str(a.corpus),population_policy=q.POLICY,data_fraction=.1,seed=42,
        full_dispatch_allowed=False,test_dispatch_allowed=False,command=q.command(check))
    verifier.verify(a,record);q.result_contract(check,record)
