"""One-off adoption tests: real bytes/Git/proc/locks, synthetic population/model metadata."""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from htp_reproduction import queue_stage3_e5_pilot10_cpu_recovery as r

q=r.original


def put(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,indent=2))


def git_commit(root):
    subprocess.run(['git','init','-q',str(root)],check=True)
    subprocess.run(['git','-C',str(root),'add','.'],check=True)
    subprocess.run(['git','-C',str(root),'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','synthetic source fixture'],check=True)
    return subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()


def test_all_six_actual_entry_closures_include_consumer_itself():
    inventories=r.worker_inventories();old=r.read(r.ROOT/q.PLAN)['worker_source_sha256']
    for stage,module in q.MODULES.items():
        mod=importlib.import_module(module)
        # Read actual entry code_paths, never an imported writer SOURCES value.
        expected={n:r.sha256(r.ROOT/n) for n in mod.code_paths(mod.__file__)}
        assert inventories[stage]==expected
        if stage=='encoding_check':
            assert len(expected)==46 and len(old[stage])==45
            assert set(expected)-set(old[stage])=={r.EXTRA}
        else:assert inventories[stage]==old[stage]
    subprocess.run([sys.executable,'-c',"import sys;from htp_reproduction.queue_stage3_e5_pilot10_cpu_recovery import worker_inventories,source_paths;worker_inventories();source_paths();assert 'torch' not in sys.modules"],check=True)


@pytest.fixture
def frozen(tmp_path,monkeypatch):
    todo=q.jobs(tmp_path);old=tmp_path/'artifacts/queues'/r.OLD_ID
    code={}
    for n in [r.EXTRA,*[f'fixture/source_{i}.py' for i in range(45)]]:
        p=tmp_path/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# explicitly synthetic source\n'+repr(n)+'\n');code[n]=r.sha256(p)
    inventories={s:dict(code) for s in q.MODULES}
    oldinventories=deepcopy(inventories);oldinventories['encoding_check'].pop(r.EXTRA)
    put(tmp_path/q.PLAN,dict(jobs=todo,worker_source_sha256=oldinventories))
    git=git_commit(tmp_path)
    source=tmp_path/'fixture/source_evidence.bin';source.write_bytes(b'synthetic evidence; no model or GPS deserialization')
    source_evidence={str(source):r.sha256(source)}
    launches=[];receipts=[]
    for i,j in enumerate(todo[:3]):
        for name in ['cost_run','cost_terminal','manifest']:
            put(Path(j[name])/'run.json',{'fixture':True})
        proof=dict(kind='authenticated_e5_pilot10_tokenizer',city=j['city'],layout=j['layout'],architecture='E3-c',
            training_run=j['tokenizer'],population_manifest=j['manifest'],policy=q.POLICY,counts=q.COUNTS[j['city']],
            epochs_verified=100,optimizer_steps=2600,final_state_equals_epoch100=True,native_cache_pinned_at_training=True,
            cost_run_sha256=r.sha256(Path(j['cost_run'])/'run.json'),cost_terminal_sha256=r.sha256(Path(j['cost_terminal'])/'run.json'))
        record=dict(experiment_id=j['experiment_id'],kind=q.KINDS[j['stage']],status='completed' if i==1 else 'passed',
            city=j['city'],layout=j['layout'],seed=42,device='cpu',cpu_threads=1,command=q.command(j),git_revision=git,
            source_code_sha256=code,source_sha256=source_evidence,full_dispatch_allowed=False,test_dispatch_allowed=False,
            formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False)
        if i==0:record['provenance']=proof
        else:
            record.update(model_provenance=proof,model_terminal=dict(path=j['model_terminal'],sha256=r.sha256(Path(j['model_terminal'])/'run.json')),
                          view=j['view'],counts=q.COUNTS[j['city']])
            if i==1:
                record.update(population_policy=q.POLICY,data_fraction=.1,population_manifest=j['manifest'],selected_unique_coverage=sum(q.COUNTS[j['city']].values()),
                    splits={s:dict(status='completed',selected_unique_coverage=True,summary=dict(samples=n)) for s,n in q.COUNTS[j['city']].items()})
            else:record.update(encoded=j['encoded'],encoded_manifest_sha256=r.sha256(Path(j['encoded'])/'run.json'))
        put(q.manifest_path(j),record)
        queue=Path(j['queue']);queue.mkdir(parents=True,exist_ok=True)
        launch=dict(job=j,command=q.command(j),git_revision=git,environment=q.ENV,output=j['output'],pid=9000+i,queue_pid=8999)
        put(queue/'launch.json',launch);launches.append(launch)
        put(queue/'launch_observation.json',dict(processes=[dict(pid=9000+i,ppid=8999,start_ticks=99,cwd=str(tmp_path),
            argv=q.command(j),module=q.MODULES[j['stage']],output=j['output'])]))
        put(queue/'exit.json',dict(exit_code=0));(queue/'worker.log').write_text('fixture exit0\n')
        if i<2:
            receipt=dict(job=j,command=q.command(j),status='completed',exit_code=0,manifest_sha256=r.sha256(q.manifest_path(j)),
                worker_git_revision=git,no_matching_process_after_exit=True)
            put(queue/'completion_receipt.json',receipt);receipts.append(receipt)
    state=dict(status='stopped_requires_review',reason="ValueError('Incomplete worker source closure')",jobs=todo,
               launches=launches,completed=receipts,source_code_sha256=code,git_revision=git)
    put(old/'state.json',state);put(old/'launch.json',{'fixture':True});put(old/'launch_observation.json',{'fixture':True})
    (old/'controller.log').write_text(state['reason'])
    names={str(old/n) for n in ('state.json','launch.json','launch_observation.json','controller.log')}
    names|={str(Path(todo[2]['queue'])/n) for n in ('launch.json','launch_observation.json','worker.log','exit.json')}
    names|={str(q.manifest_path(todo[2])),str(tmp_path/q.PLAN)}
    audit=dict(kind='e5_pilot10_cpu_controller_receipt_failure_stop_audit',queue=str(old),queue_status=state['status'],reason=state['reason'],
        launch_count=3,successful_receipt_count=2,worker=todo[2]['experiment_id'],worker_status='passed',worker_exit_code=0,
        worker_result_contract_passed=True,completion_receipt_exists=False,missing_sources=[],unequal_common_sources=[],plan_expected_count=45,actual_source_count=46,
        extra_source={r.EXTRA:code[r.EXTRA]},automatic_retry_allowed=False,old_queue_restart_allowed=False,sft_release_allowed=False,
        source_sha256={n:r.sha256(Path(n)) for n in names})
    put(old/'stopped_engineering_failure_20261115.json',audit)
    review=dict(kind='explicit_e5_pilot10_cpu_receipt_recovery_review',reviewed=True,new_controller_id=r.NEW_ID,
        output=str(tmp_path/'artifacts/queues'/r.NEW_ID),old_queue=str(old),jobs=todo,adopted_job_id=todo[2]['experiment_id'],
        existing_successful_job_ids=[j['experiment_id'] for j in todo[:2]],remaining_job_ids=[j['experiment_id'] for j in todo[3:]],
        automatic_retry_allowed=False,old_queue_restart_allowed=False,rerun_passed_worker_allowed=False,gpu_dispatch_allowed=False,
        sft_training_dispatch_allowed=False,sft_release_allowed=False,full_dispatch_allowed=False,test_dispatch_allowed=False,
        review_note='Synthetic mechanics fixture. No production model, population or numerical encoder verification.',
        worker_source_sha256=inventories,controller_source_sha256=code,adopted_source_sha256=source_evidence,
        frozen_files_sha256={n:r.sha256(Path(n)) for n in r.frozen_paths(todo,tmp_path)})
    put(tmp_path/r.REVIEW,review)
    monkeypatch.setattr(r,'worker_inventories',lambda root:inventories)
    monkeypatch.setattr(r,'source_paths',lambda root:sorted(code))
    monkeypatch.setattr(q,'processes',lambda *a:[])
    return SimpleNamespace(root=tmp_path,todo=todo,old=old,review=review,code=code,source=source,git=git)


def rebind(f):
    """Adversary also rewrites declared hashes; semantic contracts must still reject."""
    p=f.old/'stopped_engineering_failure_20261115.json';audit=r.read(p)
    audit['source_sha256']={n:r.sha256(Path(n)) for n in audit['source_sha256']};put(p,audit)
    f.review['frozen_files_sha256']={n:r.sha256(Path(n)) for n in f.review['frozen_files_sha256']}
    put(f.root/r.REVIEW,f.review)


def test_exact_adoption_preserves_every_original_byte(frozen):
    f=frozen;before=dict(f.review['frozen_files_sha256'])
    todo,verified=r.authenticate_existing(f.review,[],f.root)
    out=Path(f.review['output']);out.mkdir()
    adoption=r.create_adoption(f.review,out,verified,f.root)
    assert len(todo)==88 and len(todo[3:])==85 and len(verified)==1
    assert not (Path(todo[2]['queue'])/'completion_receipt.json').exists()
    assert adoption['receipt']['worker_reexecuted'] is False
    for j in todo[:3]:assert r.receipt_valid(j,f.review,adoption,f.root)
    assert {n:r.sha256(Path(n)) for n in before}==before
    with pytest.raises(FileExistsError):r.create_adoption(f.review,out,verified,f.root)


@pytest.mark.parametrize('defect',['source_bytes','source_rehash','wrong_exit','wrong_status','wrong_command','wrong_layout','short_inventory','extra_inventory',
    'fake_receipt','changed_original_receipt','missing_observation','wrong_observation','wrong_launch_git','wrong_launch_order','wrong_stop','short_stop_inventory',
    'remaining_history','extra_attempt','live_output','live_identity','empty_sources','different_sources','review_permission','review_jobs','wrong_controller','short_frozen_inventory'])
def test_recovery_rejects_frozen_or_semantic_tampering(frozen,defect):
    f=frozen;j=f.todo[2];p=q.manifest_path(j);record=r.read(p);live=[]
    if defect=='source_bytes':f.source.write_bytes(b'changed')
    elif defect=='source_rehash':
        path=f.root/r.EXTRA;path.write_text('changed source\n');record['source_code_sha256'][r.EXTRA]=r.sha256(path)
    elif defect=='wrong_exit':put(Path(j['queue'])/'exit.json',dict(exit_code=1))
    elif defect=='wrong_status':record['status']='failed'
    elif defect=='wrong_command':record['command']=['echo','forged']
    elif defect=='wrong_layout':record['layout']='rule_gap0s'
    elif defect=='short_inventory':record['source_code_sha256'].pop(r.EXTRA)
    elif defect=='extra_inventory':record['source_code_sha256']['extra.py']='a'*64
    elif defect=='fake_receipt':put(Path(j['queue'])/'completion_receipt.json',{})
    elif defect=='changed_original_receipt':
        rp=Path(f.todo[0]['queue'])/'completion_receipt.json';rr=r.read(rp);rr['exit_code']=1;put(rp,rr)
    elif defect=='missing_observation':put(Path(j['queue'])/'launch_observation.json',dict(processes=[]))
    elif defect=='wrong_observation':
        op=Path(j['queue'])/'launch_observation.json';o=r.read(op);o['processes'][0]['argv']=['python','-m','foreign'];put(op,o)
    elif defect=='wrong_launch_git':
        lp=Path(j['queue'])/'launch.json';l=r.read(lp);l['git_revision']='a'*40;put(lp,l)
    elif defect=='wrong_launch_order':
        sp=f.old/'state.json';s=r.read(sp);s['launches'].reverse();put(sp,s)
    elif defect=='wrong_stop':
        ap=f.old/'stopped_engineering_failure_20261115.json';a=r.read(ap);a['reason']='other';put(ap,a)
    elif defect=='short_stop_inventory':
        ap=f.old/'stopped_engineering_failure_20261115.json';a=r.read(ap);a['source_sha256'].pop(next(iter(a['source_sha256'])));put(ap,a)
    elif defect=='remaining_history':Path(f.todo[3]['queue']).mkdir()
    elif defect=='extra_attempt':Path(j['output'].replace('attempt1','attempt2')).mkdir()
    elif defect=='live_output':live=[dict(pid=999,output=j['output'])]
    elif defect=='live_identity':live=[dict(pid=9002,start_ticks=99,output='changed_argv')]
    elif defect=='empty_sources':record['source_sha256']={}
    elif defect=='different_sources':f.review['adopted_source_sha256']={str(f.source):'a'*64}
    elif defect=='review_permission':f.review['automatic_retry_allowed']=True
    elif defect=='review_jobs':f.review['jobs']=f.todo[:-1]
    elif defect=='wrong_controller':f.review['new_controller_id']='queue_elsewhere'
    elif defect=='short_frozen_inventory':f.review['frozen_files_sha256'].pop(next(iter(f.review['frozen_files_sha256'])))
    put(p,record);rebind(f)
    with pytest.raises((ValueError,RuntimeError,KeyError,FileNotFoundError)):
        r.authenticate_existing(f.review,live,f.root)
    assert not Path(f.review['output']).exists()


def test_adoption_receipt_cannot_be_rehashed_to_change_identity(frozen):
    f=frozen;_,verified=r.authenticate_existing(f.review,[],f.root);out=Path(f.review['output']);out.mkdir()
    adoption=r.create_adoption(f.review,out,verified,f.root);put(adoption['path'],{'forged':True})
    adoption['sha256']=r.sha256(Path(adoption['path']))
    with pytest.raises(ValueError,match='changed'):r.receipt_valid(f.todo[2],f.review,adoption,f.root)


def test_dependencies_use_adoption_and_never_relaunch_first_three(frozen,monkeypatch):
    f=frozen;_,verified=r.authenticate_existing(f.review,[],f.root);out=Path(f.review['output']);out.mkdir()
    adoption=r.create_adoption(f.review,out,verified,f.root);state=dict(output=str(out),launches=[],completed=[])
    monkeypatch.setattr(q,'training_health',lambda *a:{j['tokenizer']:True for j in f.todo})
    # Report-only temporary Git dirt must prevent launch, then an explicit clean fixture permits exactly job 4.
    real=subprocess.check_output
    monkeypatch.setattr(subprocess,'check_output',lambda cmd,**kw:'' if cmd[:3]==['git','status','--porcelain'] else real(cmd,**kw))
    called=[];monkeypatch.setattr(r,'launch',lambda j,*a:called.append(j))
    r.cycle(f.todo,{},state,f.review,adoption,out,f.root)
    assert called==[f.todo[3]] and state['completed_job_ids']==[j['experiment_id'] for j in f.todo[:3]]
    Path(f.todo[4]['queue']).mkdir()
    called.clear()
    with pytest.raises(RuntimeError,match='Unreviewed'):r.cycle(f.todo,{},state,f.review,adoption,out,f.root)
    assert not called


def test_collect_exit_zero_exact_46_and_actual_exit(frozen,monkeypatch):
    f=frozen;j=f.todo[2];state=dict(output=f.review['output'],completed=[])
    # Collection is tested on a distinct synthetic child; no production artifact is executed.
    child=subprocess.Popen([sys.executable,'-c','pass']);child.wait()
    children={j['output']:dict(child=child,job=j,launch=dict(git_revision=f.git))}
    r.collect(children,[dict(output=j['output'])],state,f.review,f.root)
    assert children and not state['completed']
    r.collect(children,[],state,f.review,f.root)
    assert not children and len(state['completed'])==1
    assert len(r.read(q.manifest_path(j))['source_code_sha256'])==46


def test_collect_failure_keeps_outputs_and_never_receipt(frozen):
    f=frozen;j=f.todo[3];Path(j['queue']).mkdir();put(q.manifest_path(j),{'partial':True})
    child=subprocess.Popen([sys.executable,'-c','raise SystemExit(7)']);child.wait()
    children={j['output']:dict(child=child,job=j,launch={})}
    with pytest.raises(RuntimeError,match='worker_exit_7'):
        r.collect(children,[],dict(completed=[]),f.review,f.root)
    assert r.read(Path(j['queue'])/'exit.json')['exit_code']==7
    assert q.manifest_path(j).exists() and not (Path(j['queue'])/'completion_receipt.json').exists()


def test_new_controller_does_not_hide_other_same_module(frozen,monkeypatch):
    f=frozen;out=Path(f.review['output'])
    rows=[dict(pid=os.getpid(),module=r.MODULE,output=str(out)),
          dict(pid=os.getppid(),module=r.MODULE,output=str(out)),
          dict(pid=88888,module=r.MODULE,output=str(out),argv=[])]
    assert r.blockers(rows,f.todo,out)==[rows[2]]


def test_real_gated_proc_and_shared_slot(tmp_path):
    lock=tmp_path/'slot';marker=tmp_path/'done'
    script="import fcntl,pathlib,sys;f=open(sys.argv[1],'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);pathlib.Path(sys.argv[2]).write_text('done')"
    import fcntl
    with lock.open('a') as slot,(tmp_path/'log').open('w') as log:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cmd=[sys.executable,'-c',script,str(lock),str(marker),'-m',q.MODULES['task'],'--output',str(tmp_path/'output')]
        child,pipe,wrapper=q.spawn_gated(cmd,tmp_path,os.environ.copy(),log)
        try:
            assert child.poll() is None and not marker.exists()
            observed=[p for p in q.processes(tmp_path) if p['pid']==child.pid]
            assert observed[0]['output']==str(tmp_path/'output') and observed[0]['start_ticks']>0
            fcntl.flock(slot,fcntl.LOCK_UN);os.write(pipe,b'go\n');os.close(pipe);pipe=None
            assert child.wait(timeout=10)==0 and marker.read_text()=='done'
        finally:
            if pipe is not None:os.close(pipe)
            if child.poll() is None:child.terminate();child.wait()


def test_cli_help_and_no_full_gpu_resume_switches():
    result=subprocess.run([sys.executable,'-m',r.MODULE,'--help'],capture_output=True,text=True,check=True)
    assert '--review' in result.stdout and '--output' in result.stdout
    for flag in ('--gpu','--mode','--resume','--retry'):assert flag not in result.stdout


def configure_main(f,monkeypatch):
    (f.root/'artifacts/gpu_locks').mkdir(parents=True,exist_ok=True)
    put(f.root/r.REVIEW,f.review);git=git_commit(f.root)
    monkeypatch.setattr(r,'ROOT',f.root);monkeypatch.setattr(r,'revision',lambda:git)
    # Defaults bind production ROOT, so wrap only the fixture root boundary.
    real_review=r.review_contract;real_auth=r.authenticate_existing;real_adopt=r.create_adoption
    monkeypatch.setattr(r,'review_contract',lambda review,root=f.root:real_review(review,root))
    monkeypatch.setattr(r,'authenticate_existing',lambda review,live,root=f.root:real_auth(review,live,root))
    monkeypatch.setattr(r,'create_adoption',lambda review,out,verified,root=f.root:real_adopt(review,out,verified,root))
    original_verify=q.verify_sources
    monkeypatch.setattr(q,'verify_sources',lambda record,root=f.root:original_verify(record,root))
    original_jobs=q.jobs;monkeypatch.setattr(q,'jobs',lambda root=f.root:original_jobs(root))
    monkeypatch.setattr(q,'training_health',lambda *a:{j['tokenizer']:True for j in f.todo})
    for k,v in q.ENV.items():monkeypatch.setenv(k,v)
    monkeypatch.setattr(sys,'argv',['recovery','--review',str(f.root/r.REVIEW),'--output',f.review['output']])


def test_controller_start_authenticate_adopt_and_never_restart(frozen,monkeypatch):
    f=frozen;configure_main(f,monkeypatch)
    def finish(todo,children,state,review,adoption,out):
        assert not children and not state['launches'] and state['adopted_existing_count']==3
        assert r.receipt_valid(todo[2],review,adoption,f.root)
        state['status']='completed'
    monkeypatch.setattr(r,'cycle',finish);r.main()
    state=r.read(Path(f.review['output'])/'state.json')
    assert state['status']=='completed' and state['existing_source_files_rehashed']==1
    assert not (Path(f.todo[2]['queue'])/'completion_receipt.json').exists()
    with pytest.raises(ValueError,match='history'):r.main()


def test_startup_failure_is_retained_without_dispatch(frozen,monkeypatch):
    f=frozen;configure_main(f,monkeypatch)
    def fail(*a):raise ValueError('synthetic immutable evidence mismatch')
    monkeypatch.setattr(r,'authenticate_existing',fail)
    monkeypatch.setattr(r,'cycle',lambda *a:pytest.fail('must not dispatch'))
    with pytest.raises(ValueError,match='immutable evidence'):r.main()
    state=r.read(Path(f.review['output'])/'state.json')
    assert state['status']=='stopped_requires_review' and not state['launches']
    assert not (Path(f.review['output'])/r.ADOPTION).exists()
    with pytest.raises(ValueError,match='history'):r.main()


def test_uncommitted_review_refused_before_output(frozen,monkeypatch):
    f=frozen;configure_main(f,monkeypatch)
    f.review['review_note']+=' Changed after commit.';put(f.root/r.REVIEW,f.review)
    with pytest.raises(ValueError,match='Git'):r.main()
    assert not Path(f.review['output']).exists()


def test_changed_frozen_evidence_stops_cycle_before_dispatch(frozen,monkeypatch):
    f=frozen;_,verified=r.authenticate_existing(f.review,[],f.root);out=Path(f.review['output']);out.mkdir()
    adoption=r.create_adoption(f.review,out,verified,f.root)
    (f.old/'controller.log').write_text('changed')
    monkeypatch.setattr(r,'launch',lambda *a:pytest.fail('must not dispatch'))
    with pytest.raises(ValueError,match='Frozen evidence'):
        r.cycle(f.todo,{},dict(launches=[],completed=[]),f.review,adoption,out,f.root)
