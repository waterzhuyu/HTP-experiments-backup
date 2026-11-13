from copy import deepcopy
import json
from pathlib import Path

import pytest

from htp_reproduction import queue_stage2_remaining_sft as q


def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))


def prepare(job,root,monkeypatch):
    monkeypatch.setattr(q,'task_ready',lambda _: (True,'already tested task gate'))
    for name in q.TRAIN_SOURCES:
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
    write(Path(job['corpus'])/'run.json',{'fixture':'exact task manifest'})
    write(job['verification'],{'fixture':'exact task verification'})
    n=q.CITY_COUNTS[job['city']]['train']
    r=dict(kind='stage2_sft_cpu_preflight',status='completed',mode='preflight',seed=42,
        city=job['city'],variant=job['variant'],task=job['task'],full_train_rows=n,config=deepcopy(q.CONFIG),
        budget=q.update_budget(n),source_task_run_sha256=q.sha256(Path(job['corpus'])/'run.json'),
        terminal_verification_sha256=q.sha256(job['verification']),base_model='/fixture/base',base_model_files_sha256={'weights':'hash'},
        source_code_sha256={name:q.sha256(root/name) for name in q.TRAIN_SOURCES})
    write(Path(job['preflight'])/'run.json',r)
    eng=dict(r,kind='stage2_task_sft_engineering',mode='engineering',optimizer_steps=2,physical_optimizer_updates=3,
        experiment_id=Path(job['engineering']).name,checkpoint_replay={'passed':True},real_gpu_loss_equivalence={'dense':1,'answer_only':1},
        full_training_completed=False,new_parameter_max_updates={'trainable_tokens_delta':.01})
    write(Path(job['engineering'])/'run.json',eng)
    full=dict(r,kind='stage2_full_task_sft',mode='full',git_revision='fixture',experiment_id=Path(job['sft_run']).name,
        optimizer_steps=q.update_budget(n)['total_updates'],engineering_only=False,full_training_completed=True,completed_epochs=2,
        engineering_gate=dict(passed=True,path=job['engineering'],run_sha256=q.sha256(Path(job['engineering'])/'run.json')))
    write(Path(job['sft_run'])/'run.json',full)
    return r,eng,full


def test_remaining_matrix_and_exact_own_task_commands(tmp_path):
    jobs=q.jobs(tmp_path)
    assert len(jobs)==30 and len({j['output'] for j in jobs})==30
    assert len({(j['city'],j['variant'],j['task']) for j in jobs})==10
    assert not any(j['variant']=='E3-a' and j['task']=='given_route' for j in jobs)
    for j in jobs:
        cmd=q.command(j,None if j['mode']=='verification' else 4)
        if j['mode']=='verification':assert '--gpu' not in cmd and cmd[cmd.index('--sft-run')+1]==j['sft_run']
        else:
            assert cmd[cmd.index('--variant')+1]==j['variant'] and cmd[cmd.index('--task')+1]==j['task']
            assert cmd[cmd.index('--gpu')+1]=='4'
            if j['mode']=='full':assert cmd[cmd.index('--engineering-run')+1]==j['engineering']
        assert cmd[cmd.index('--output')+1]==j['output']


@pytest.mark.parametrize('mode',['engineering','full','verification'])
def test_completed_own_chain_enables_each_stage(tmp_path,monkeypatch,mode):
    job=next(j for j in q.jobs(tmp_path) if j['variant']=='E3-c' and j['task']=='destination' and j['mode']==mode)
    assert not q.readiness(job,tmp_path)[0]
    prepare(job,tmp_path,monkeypatch);assert q.readiness(job,tmp_path)[0]
    (tmp_path/q.TRAIN_SOURCES[0]).write_text('changed after CPU preflight')
    assert not q.readiness(job,tmp_path)[0]


@pytest.mark.parametrize('change',[{'status':'failed'},{'city':'porto'},{'variant':'E3-b'},{'task':'given_route'},
    {'seed':1},{'full_train_rows':64},{'source_task_run_sha256':'changed'},{'terminal_verification_sha256':'changed'}])
def test_engineering_never_bypasses_own_complete_preflight(tmp_path,monkeypatch,change):
    job=q.jobs(tmp_path)[0];r,_,_=prepare(job,tmp_path,monkeypatch)
    r.update(change);write(Path(job['preflight'])/'run.json',r)
    assert not q.readiness(job,tmp_path)[0]


@pytest.mark.parametrize('change',[{'status':'failed'},{'optimizer_steps':1},{'physical_optimizer_updates':2},
    {'task':'given_route'},{'variant':'E3-b'},{'new_parameter_max_updates':{}},{'checkpoint_replay':{'passed':False}}])
def test_full_run_requires_successful_real_check_from_same_task(tmp_path,monkeypatch,change):
    job=q.jobs(tmp_path)[1];_,eng,_=prepare(job,tmp_path,monkeypatch);eng.update(change)
    write(Path(job['engineering'])/'run.json',eng);assert not q.readiness(job,tmp_path)[0]


@pytest.mark.parametrize('change',[{'status':'running'},{'status':'failed'},{'completed_epochs':1},
    {'optimizer_steps':2},{'task':'given_route'},{'source_task_run_sha256':'different'}])
def test_cpu_terminal_waits_for_full_exact_training(tmp_path,monkeypatch,change):
    job=q.jobs(tmp_path)[2];_,_,full=prepare(job,tmp_path,monkeypatch);full.update(change)
    write(Path(job['sft_run'])/'run.json',full);assert not q.readiness(job,tmp_path)[0]


def fake_process(proc,pid,root,argv):
    d=proc/str(pid);d.mkdir(parents=True);(d/'cwd').symlink_to(root,target_is_directory=True)
    (d/'cmdline').write_bytes(b'\0'.join(s.encode() for s in argv)+b'\0')


def test_pending_true_gpu_process_is_reserved_before_memory_appears(tmp_path):
    proc=tmp_path/'proc';proc.mkdir();root=tmp_path/'root';root.mkdir()
    argv=['python','-m',q.TRAIN_MODULE,'--gpu','0','--output','new_run']
    fake_process(proc,1,root,argv);fake_process(proc,2,root,['uv','run']+argv)
    fake_process(proc,3,tmp_path,['python','-m',q.TRAIN_MODULE,'--gpu','1'])
    fake_process(proc,4,root,['echo',' '.join(argv)])
    live=q.processes(proc,root);assert sorted(p['pid'] for p in live)==[1,2]
    assert {p['output'] for p in live}=={str(root/'new_run')}
    assert q.available_gpus('0, 0, 0\n1, 100, 1\n2, 101, 0\n3, 0, 2',live)==[1]
    fake_process(proc,5,root,['python','-m','htp_reproduction.unknown','--gpus','unresolved'])
    assert q.available_gpus('0, 0, 0\n1, 0, 0',q.processes(proc,root))==[]


def test_launch_rechecks_worker_and_history_without_starting(monkeypatch,tmp_path):
    job=q.jobs(tmp_path)[0];monkeypatch.setattr(q,'revision',lambda:'test')
    monkeypatch.setattr(q,'processes',lambda:[dict(output=job['output'])])
    monkeypatch.setattr(q.subprocess,'Popen',lambda *a,**kw:pytest.fail('Duplicate worker started'))
    with pytest.raises(RuntimeError,match='Existing'):q.launch(job,1,{'launches':[]},{})
    monkeypatch.setattr(q,'processes',lambda:[])
    Path(job['queue'].replace('attempt1','attempt0')).mkdir(parents=True)
    with pytest.raises(RuntimeError,match='Existing'):q.launch(job,1,{'launches':[]},{})


def test_worker_commands_cannot_misroute_cpu_or_omit_gpu(tmp_path):
    jobs=q.jobs(tmp_path)
    with pytest.raises(ValueError):q.command(jobs[0])
    with pytest.raises(ValueError):q.command(jobs[2],0)
    assert set(q.TRAIN_SOURCES+q.VERIFY_SOURCES+q.TASK_SOURCES).issubset(q.SOURCES)
    assert all((q.ROOT/name).is_file() for name in q.SOURCES)
