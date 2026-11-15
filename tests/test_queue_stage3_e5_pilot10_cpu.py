"""CPU scheduling only: real CLI/proc/lock handoff and synthetic admission evidence."""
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
from htp_reproduction import queue_stage3_e5_pilot10_cpu as q
from test_stage3_e5_pilot10_task_corpus import build,models,tokenizer
from htp_reproduction import verify_stage3_e5_pilot10_task_corpus as task_verify


def put(path,r):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(r))


def test_closed_plan_and_import_closure():
    todo=q.jobs();assert len(todo)==88 and len({j['experiment_id'] for j in todo})==88
    assert Counter(j['stage'] for j in todo)==dict(model=8,encode=16,encoding_check=16,task=16,task_check=16,preflight=16)
    prior=set()
    for j in todo:
        assert set(j['dependencies'])<=prior;prior.add(j['experiment_id'])
        cmd=q.command(j);assert not {'--gpu','--mode','--split'}&set(cmd)
        assert 'gap60' not in str(j) and 'fixed8' not in str(j)
        assert ('--labels' in cmd)==(j.get('task')=='destination' and j['stage'] in ['task','task_check','preflight'])
    paths=q.source_paths()
    for mod in q.MODULES.values():
        m=importlib.import_module(mod)
        inventory=getattr(m,'SOURCES',m.code_paths(m.__file__) if hasattr(m,'code_paths') else [])
        assert set(inventory)<=set(paths)
    subprocess.run([sys.executable,'-c',"import sys;from htp_reproduction.queue_stage3_e5_pilot10_cpu import source_paths;source_paths();assert 'torch' not in sys.modules"],check=True)


@pytest.mark.parametrize('position',range(11))
def test_actual_worker_cli_without_execution(position,tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[position];cmd=q.command(j);mod=importlib.import_module(cmd[5]);original=argparse.ArgumentParser.parse_args
    class Parsed(Exception):pass
    def parse(parser,*args,**kw):
        ns=original(parser,*args,**kw)
        assert ns.city==j['city'] and ns.layout==j['layout'] and ns.output==Path(j['output'])
        assert not hasattr(ns,'gpu') and not hasattr(ns,'mode')
        raise Parsed
    monkeypatch.setattr(sys,'argv',[cmd[5],*cmd[6:]]);monkeypatch.setattr(argparse.ArgumentParser,'parse_args',parse)
    with pytest.raises(Parsed):mod.main()
    assert not Path(j['output']).exists()


def producer(tmp_path,monkeypatch,status='running'):
    j=q.jobs(tmp_path)[0];p=Path(j['tokenizer']);reg=tmp_path/q.REGISTRIES[0]
    for k in ['manifest','cost_run','cost_terminal']:put(Path(j[k])/'run.json',{})
    cmd=['uv','run','--frozen','python','-m',q.TRAIN_MODULE,'--gpu','0','--output',str(p)]
    registry=dict(kind='explicit_single_dispatch_e5_pilot10_tokenizer_registry',reviewed=True,automatic_retry_allowed=False,
        source_code_sha256={'synthetic':'a'*64},jobs=[dict(experiment_id=p.name,command=cmd)])
    put(reg,registry);queue=tmp_path/'artifacts/queues'/p.name
    put(queue/'launch.json',dict(experiment_id=p.name,registry=str(reg),registry_sha256=q.sha256(reg),command=cmd,git_revision='a'*40))
    r=dict(kind='stage3_e5_pilot10_tokenizer_training',experiment_id=p.name,output=str(p),city=j['city'],layout=j['layout'],seed=42,
        population_policy=q.POLICY,data_fraction=.1,epochs=100,population_manifest=j['manifest'],
        population_manifest_sha256=q.sha256(Path(j['manifest'])/'run.json'),cost_run=j['cost_run'],cost_terminal=j['cost_terminal'],
        cost_run_sha256=q.sha256(Path(j['cost_run'])/'run.json'),cost_terminal_sha256=q.sha256(Path(j['cost_terminal'])/'run.json'),
        full_dispatch_allowed=False,test_dispatch_allowed=False,git_revision='a'*40,source_code_sha256=registry['source_code_sha256'],status=status)
    if status=='completed':
        p.mkdir(parents=True,exist_ok=True);(p/'model.pt').write_bytes(b'synthetic readiness; never deserialized')
        r.update(completed_epochs=100,optimizer_steps=2600,expected_optimizer_steps=2600,training_dataset_rows=51653,
            pilot_train_population_verified=51653,checkpoint_sha256=q.sha256(p/'model.pt'));put(queue/'exit.json',{'exit_code':0})
    put(p/'run.json',r);monkeypatch.setattr(q,'verify_sources',lambda *a:None)
    live=[dict(pid=999,ppid=998,start_ticks=1,cwd=str(tmp_path),argv=cmd,module=q.TRAIN_MODULE,output=str(p))]
    return j,r,live,queue


def test_running_or_completed_live_never_ready(tmp_path,monkeypatch):
    j,r,live,queue=producer(tmp_path,monkeypatch)
    assert q.training_health([j],live,tmp_path)=={j['tokenizer']:False}
    with pytest.raises(ValueError,match='orphan'):q.training_health([j],[],tmp_path)
    j,r,live,queue=producer(tmp_path,monkeypatch,'completed')
    assert not q.training_health([j],live,tmp_path)[j['tokenizer']]
    assert q.training_health([j],[],tmp_path)[j['tokenizer']]
    (Path(j['tokenizer'])/'model.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA'):q.training_health([j],[],tmp_path)


@pytest.mark.parametrize('defect',['failed','cancelled','unknown','epoch','steps','exit','missing_exit','argv','history','population','registry'])
def test_failed_unknown_partial_or_foreign_training_stops(tmp_path,monkeypatch,defect):
    j,r,live,queue=producer(tmp_path,monkeypatch,'completed');live=[]
    if defect in ['failed','cancelled','unknown']:r['status']=defect
    elif defect=='epoch':r['completed_epochs']=99
    elif defect=='steps':r['optimizer_steps']=2599
    elif defect=='exit':put(queue/'exit.json',{'exit_code':1})
    elif defect=='missing_exit':(queue/'exit.json').unlink()
    elif defect=='argv':live=[dict(output=j['tokenizer'],module='foreign',argv=[])]
    elif defect=='history':Path(j['tokenizer'].replace('attempt1','attempt2')).mkdir()
    elif defect=='population':r['population_manifest']='foreign'
    elif defect=='registry':put(tmp_path/q.REGISTRIES[0],{})
    put(Path(j['tokenizer'])/'run.json',r)
    with pytest.raises((ValueError,KeyError)):q.training_health([j],live,tmp_path)


def test_real_proc_identifies_output_not_consumed_source(tmp_path):
    # A harmless real process with module/output arguments; the process does not import a worker.
    script="import time;time.sleep(20)"
    cmd=[sys.executable,'-c',script,'-m',q.TRAIN_MODULE,'--tokenizer',str(tmp_path/'source'),'--output',str(tmp_path/'output')]
    child=subprocess.Popen(cmd,cwd=tmp_path)
    try:
        rows=[p for p in q.processes(tmp_path) if p['pid']==child.pid]
        assert len(rows)==1 and rows[0]['output']==str(tmp_path/'output') and rows[0]['ppid']==os.getpid() and rows[0]['start_ticks']>0
        assert q.cpu_blockers(rows,[])==rows
        assert q.cpu_blockers(rows,[dict(tokenizer=str(tmp_path/'output'))])==[]
    finally:child.terminate();child.wait()


def test_gated_child_imports_only_after_unlock_and_owns_real_flock(tmp_path):
    lock=tmp_path/'slot';done=tmp_path/'done';logpath=tmp_path/'log'
    script="import fcntl,pathlib,sys;f=open(sys.argv[1],'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);pathlib.Path(sys.argv[2]).write_text('locked')"
    with lock.open('a') as handle,logpath.open('w') as log:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        child,pipe,wrapper=q.spawn_gated([sys.executable,'-c',script,str(lock),str(done)],tmp_path,os.environ.copy(),log)
        try:
            assert child.poll() is None and not done.exists()
            fcntl.flock(handle,fcntl.LOCK_UN);os.write(pipe,b'go\n');os.close(pipe);pipe=None
            assert child.wait(timeout=10)==0 and done.read_text()=='locked'
        finally:
            if pipe is not None:os.close(pipe)
            if child.poll() is None:child.terminate();child.wait()


def test_git_and_current_source_both_checked(tmp_path):
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    (tmp_path/'x.py').write_text('x=1\n')
    subprocess.run(['git','-C',str(tmp_path),'add','x.py'],check=True)
    subprocess.run(['git','-C',str(tmp_path),'-c','user.email=test@example.invalid','-c','user.name=Test','commit','-qm','fixture'],check=True)
    rev=subprocess.check_output(['git','-C',str(tmp_path),'rev-parse','HEAD'],text=True).strip()
    r=dict(git_revision=rev,source_code_sha256={'x.py':q.sha256(tmp_path/'x.py')});q.verify_sources(r,tmp_path)
    (tmp_path/'x.py').write_text('x=2\n')
    with pytest.raises(ValueError,match='Current'):q.verify_sources(r,tmp_path)
    r['source_code_sha256']['x.py']=q.sha256(tmp_path/'x.py')
    with pytest.raises(ValueError,match='Git'):q.verify_sources(r,tmp_path)


def test_new_failure_stops_before_any_dispatch(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'processes',lambda *a:[])
    def failure(*a):raise ValueError('another tokenizer failed')
    monkeypatch.setattr(q,'training_health',failure)
    monkeypatch.setattr(q,'launch',lambda *a:pytest.fail('must not dispatch'))
    with pytest.raises(ValueError,match='failed'):q.cycle(q.jobs(tmp_path),{},dict(launches=[],completed=[]),tmp_path)


@pytest.mark.parametrize('stage',['model','encode','encoding_check','task','task_check','preflight'])
def test_any_partial_history_stops_without_retry(tmp_path,monkeypatch,stage):
    todo=q.jobs(tmp_path);j=next(v for v in todo if v['stage']==stage);Path(j['queue']).mkdir(parents=True)
    monkeypatch.setattr(q,'processes',lambda *a:[]);monkeypatch.setattr(q,'training_health',lambda *a:{v['tokenizer']:False for v in todo})
    monkeypatch.setattr(q,'launch',lambda *a:pytest.fail('retry'))
    with pytest.raises(RuntimeError,match='Historical'):q.cycle(todo,{},dict(launches=[],completed=[]),tmp_path)


@pytest.mark.parametrize('task',['given_route','destination'])
def test_actual_three_trip_task_writer_terminal_is_consumed(tmp_path,models,tokenizer,monkeypatch,task):
    a,r,fresh,proof=build(tmp_path,models,monkeypatch,task);terminal={};task_verify.verify(a,terminal)
    # Production population/model/cost/Git certificates are explicitly synthetic here.
    counts={'train':2,'validation':1};monkeypatch.setitem(q.COUNTS,'porto',counts)
    j=next(v for v in q.jobs(tmp_path) if v['city']=='porto' and v['layout']=='road_only' and v['stage']=='task_check' and v['task']==task)
    j.update(corpus=str(a.corpus),tokenizer=str(a.tokenizer),manifest=str(a.manifest))
    for key in ['cost_run','cost_terminal','model_terminal','encoded_terminal']:put(Path(j[key])/'run.json',{})
    proof.update(architecture='E3-c',training_run=j['tokenizer'],policy=q.POLICY,counts=counts,epochs_verified=100,optimizer_steps=2600,
        final_state_equals_epoch100=True,native_cache_pinned_at_training=True,
        cost_run_sha256=q.sha256(Path(j['cost_run'])/'run.json'),cost_terminal_sha256=q.sha256(Path(j['cost_terminal'])/'run.json'))
    terminal.update(experiment_id=j['experiment_id'],kind=q.KINDS['task_check'],status='passed',city='porto',layout='road_only',task=task,
        seed=42,device='cpu',cpu_threads=1,command=q.command(j),full_dispatch_allowed=False,test_dispatch_allowed=False,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,corpus=j['corpus'],model_provenance=proof,
        model_terminal=dict(path=j['model_terminal'],sha256=q.sha256(Path(j['model_terminal'])/'run.json')),
        encoding_terminal=dict(path=j['encoded_terminal'],sha256=q.sha256(Path(j['encoded_terminal'])/'run.json')),git_revision='a'*40)
    q.result_contract(j,terminal)
    put(q.manifest_path(j),terminal)
    receipt=dict(job=j,command=q.command(j),status='completed',exit_code=0,manifest_sha256=q.sha256(q.manifest_path(j)),worker_git_revision='a'*40,no_matching_process_after_exit=True)
    put(Path(j['queue'])/'completion_receipt.json',receipt);assert q.receipt_valid(j)
    for field in ['layout','model_provenance','model_terminal','encoding_terminal','source_run_sha256','splits','actual_budget_matched','command']:
        bad=deepcopy(terminal);bad[field]='wrong'
        with pytest.raises((ValueError,TypeError,KeyError,AttributeError)):q.result_contract(j,bad)
    terminal['splits']['validation']['rows']=0;put(q.manifest_path(j),terminal)
    receipt['manifest_sha256']=q.sha256(q.manifest_path(j));put(Path(j['queue'])/'completion_receipt.json',receipt)
    with pytest.raises(ValueError):q.receipt_valid(j)


def test_failed_child_retains_exit_and_stops(tmp_path):
    j=q.jobs(tmp_path)[0];Path(j['queue']).mkdir(parents=True)
    child=subprocess.Popen([sys.executable,'-c','raise SystemExit(7)']);child.wait()
    children={j['output']:dict(job=j,child=child,launch={})}
    with pytest.raises(RuntimeError,match='worker_exit_7'):q.collect(children,[],dict(completed=[]),tmp_path)
    assert q.read(Path(j['queue'])/'exit.json')['exit_code']==7 and children
    assert not (Path(j['queue'])/'completion_receipt.json').exists()


def test_registered_worker_closure_cannot_be_shortened(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];put(tmp_path/q.PLAN,dict(worker_source_sha256={'model':{'one.py':'a'*64,'two.py':'b'*64}}))
    monkeypatch.setattr(q,'verify_sources',lambda *a:None)
    q.verify_worker_sources(j,dict(source_code_sha256={'one.py':'a'*64,'two.py':'b'*64}),tmp_path)
    with pytest.raises(ValueError,match='Incomplete'):q.verify_worker_sources(j,dict(source_code_sha256={'one.py':'a'*64}),tmp_path)


def test_existing_queue_and_output_cannot_restart(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path);monkeypatch.setattr(q,'revision',lambda:'a'*40)
    for k,v in q.ENV.items():monkeypatch.setenv(k,v)
    out=tmp_path/'artifacts/queues/queue_stage3_e5_pilot10_cpu_fixture_attempt1';out.mkdir(parents=True)
    monkeypatch.setattr(sys,'argv',['queue','--output',str(out)])
    with pytest.raises(ValueError,match='history'):q.main()
    assert list(out.iterdir())==[]


def test_child_exit_zero_requires_actual_argv_disappearance(tmp_path,monkeypatch):
    j=q.jobs(tmp_path)[0];Path(j['queue']).mkdir(parents=True);put(q.manifest_path(j),dict(git_revision='a'*40))
    child=subprocess.Popen([sys.executable,'-c','pass']);child.wait()
    children={j['output']:dict(job=j,child=child,launch={'git_revision':'a'*40})};state=dict(completed=[])
    monkeypatch.setattr(q,'result_contract',lambda *a:None);monkeypatch.setattr(q,'verify_worker_sources',lambda *a:None)
    q.collect(children,[dict(output=j['output'])],state,tmp_path)
    assert children and not state['completed'] and not (Path(j['queue'])/'completion_receipt.json').exists()
    q.collect(children,[],state,tmp_path)
    assert not children and len(state['completed'])==1
    assert q.read(Path(j['queue'])/'completion_receipt.json')['no_matching_process_after_exit'] is True
