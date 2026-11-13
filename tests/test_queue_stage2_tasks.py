import copy
import json
from pathlib import Path

import pytest

from htp_reproduction import queue_stage2_tasks as q


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def completed(job,kind):
    counts=q.CITY_COUNTS[job['city']]
    return dict(kind=kind,status='completed',seed=42,city=job['city'],variant=job['variant'],view=job['view'],
        task=job['task'],experiment_id=Path(job['corpus']).name,git_revision='fixture',counts=counts,
        full_unique_coverage=sum(counts.values()),splits={s:dict(status='completed',samples=n,expected=n,
            full_unique_coverage=True,summary=dict(samples=n)) for s,n in counts.items()})


def task_dependencies(job):
    r=completed(job,'stage2_full_task_corpus');write(Path(job['corpus'])/'run.json',r)
    write(job['budget_verification'],dict(kind='stage2_token_budget_terminal_verification',status='passed',city=job['city']))
    v=dict(kind='stage2_task_corpus_terminal_verification',status='passed',city=job['city'],variant=job['variant'],
        task=job['task'],full_unique_coverage=r['full_unique_coverage'],source_experiment_id=r['experiment_id'],
        source_git_revision='fixture',source_run_sha256=q.sha256(Path(job['corpus'])/'run.json'),
        splits={s:dict(rows=n,complete_unique_ids=True,all_text_and_token_boundaries_verified=True)
            for s,n in r['counts'].items()})
    write(job['verification'],v);return r,v


def test_complete_matrix_no_repeated_existing_baselines(tmp_path):
    jobs=q.jobs(tmp_path)
    assert len(jobs)==30 and len({j['output'] for j in jobs})==30
    assert len({j['queue'] for j in jobs})==30
    assert not any(j['variant']=='E3-a' and j['task']=='given_route' for j in jobs)
    assert len({(j['city'],j['variant'],j['task']) for j in jobs})==10
    for j in jobs:
        cmd=q.command(j)
        assert '--gpu' not in cmd and cmd[0:4]==['uv','run','--frozen','python']
        if j['stage']=='verification':assert ('--budget-verification' in cmd)==(j['task']=='given_route')
        if j['stage']=='preflight':assert cmd[cmd.index('--mode')+1]=='preflight'
        if j['task']=='destination':assert 'prefix80_full_encoding' in j['encoded']
        else:assert 'full_native_full_encoding' in j['encoded']


def test_export_gate_needs_all_splits_and_independent_labels(tmp_path):
    job=q.jobs(tmp_path)[0];r=completed(job,'stage2_full_encoded_corpus')
    assert not q.dependency_ready(job)[0]
    write(Path(job['encoded'])/'run.json',r)
    assert not q.dependency_ready(job)[0]
    labels=dict(kind='stage2_full_destination_labels',status='completed',seed=42,city=job['city'],
        counts=r['counts'],splits={s:dict(samples=n) for s,n in r['counts'].items()})
    write(Path(job['labels'])/'run.json',labels)
    assert q.dependency_ready(job)[0]
    for changed in [dict(status='running'),dict(seed=7),dict(variant='E3-b'),dict(view='full_native'),dict(full_unique_coverage=1)]:
        invalid=dict(r,**changed);write(Path(job['encoded'])/'run.json',invalid)
        assert not q.dependency_ready(job)[0]
    invalid=copy.deepcopy(r);invalid['splits']['test']['summary']['samples']-=1
    write(Path(job['encoded'])/'run.json',invalid)
    assert not q.dependency_ready(job)[0]


@pytest.mark.parametrize('task',['given_route','destination'])
def test_passed_check_must_match_immutable_full_task(tmp_path,task):
    job=next(j for j in q.jobs(tmp_path) if j['variant']=='E3-b' and j['task']==task and j['stage']=='preflight')
    r,v=task_dependencies(job);assert q.dependency_ready(job)[0]
    wrong=copy.deepcopy(v);wrong['splits']['test']['all_text_and_token_boundaries_verified']=False
    write(job['verification'],wrong);assert not q.dependency_ready(job)[0]
    write(job['verification'],v);r['post_check_tampering']=True;write(Path(job['corpus'])/'run.json',r)
    assert not q.dependency_ready(job)[0]
    task_dependencies(job)
    if task=='given_route':
        Path(job['budget_verification']).unlink();assert not q.dependency_ready(job)[0]
    else:
        Path(job['budget_verification']).unlink();assert q.dependency_ready(job)[0]


def test_corrupt_or_failed_dependencies_wait_without_retry(tmp_path):
    job=q.jobs(tmp_path)[1];r,_=task_dependencies(job)
    r['status']='failed';write(Path(job['corpus'])/'run.json',r)
    assert not q.dependency_ready(job)[0]
    (Path(job['corpus'])/'run.json').write_text('{')
    assert not q.dependency_ready(job)[0]


def test_any_attempt_output_or_launch_counts_as_history(tmp_path):
    job=q.jobs(tmp_path)[0]
    assert not q.existing_attempts(job)
    historical=Path(job['queue'].replace('attempt1','attempt0'));historical.mkdir(parents=True)
    assert str(historical) in q.existing_attempts(job)
    historical.rmdir();Path(job['output']).parent.mkdir(parents=True)
    Path(job['output']).symlink_to(tmp_path/'missing_target')
    assert str(Path(job['output'])) in q.existing_attempts(job)


def fake_process(proc,pid,root,argv):
    d=proc/str(pid);d.mkdir(parents=True);(d/'cwd').symlink_to(root,target_is_directory=True)
    (d/'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv)+b'\0')


def test_actual_argv_deduplicates_uv_and_worker_and_excludes_gpu_sft(tmp_path):
    root=tmp_path/'root';root.mkdir();proc=tmp_path/'proc';proc.mkdir()
    module=q.MODULES['preflight'];args=['python3','-m',module,'--mode','preflight','--output','result']
    fake_process(proc,1,root,args);fake_process(proc,2,root,['uv','run','--frozen']+args)
    fake_process(proc,3,root,[s if s!='preflight' else 'full' for s in args])
    fake_process(proc,4,tmp_path,args)
    fake_process(proc,5,root,['bash','-c',' '.join(args)])
    fake_process(proc,6,root,['python','-m',q.MODULES['corpus']])
    live=q.live_workers(proc,root)
    assert sorted(p['pid'] for p in live[str(root/'result')])==[1,2]
    assert set(live)=={str(root/'result'),'unknown_output_pid_6'}


def test_pin_set_covers_existing_worker_source_contracts():
    from htp_reproduction.stage2_sft_run import SOURCES as sft
    from htp_reproduction.stage2_task_corpus import SOURCES as corpus
    assert set(sft+corpus).issubset(q.SOURCES)
    assert all((q.ROOT/p).is_file() for p in q.SOURCES)
