from copy import deepcopy
import json
from pathlib import Path

from htp_reproduction.h1_sources import CITY_COUNTS
from htp_reproduction.stage2_sft_core import CONFIG
from htp_reproduction.stage2_sft_run import update_budget
import htp_reproduction.queue_stage2_sft_verification as queue


def test_verifier_only_releases_two_completed_full_new_task_runs(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'ROOT',tmp_path);jobs=queue.jobs()
    assert len(jobs)==2 and len({j['output'] for j in jobs})==2
    assert all('full_sft_seed42_attempt1' in j['sft_run'] for j in jobs)
    job=jobs[0];assert queue.dependency_ready(job)==(False,'waiting_full_sft_start')
    path=Path(job['sft_run']);path.mkdir(parents=True);n=CITY_COUNTS['chengdu']['train']
    record=dict(kind='stage2_full_task_sft',status='completed',mode='full',city='chengdu',seed=42,
        full_training_completed=True,engineering_only=False,completed_epochs=2,full_train_rows=n,
        optimizer_steps=update_budget(n)['total_updates'],config=deepcopy(CONFIG),budget=update_budget(n),
        git_revision='test',variant='E3-a',task='given_route',engineering_gate={'passed':True},experiment_id=job['experiment_id'])
    (path/'run.json').write_text(json.dumps(record));assert queue.dependency_ready(job)[0]
    for key,value in [('status','running'),('status','failed'),('mode','engineering'),('city','porto'),
            ('variant','E3-b'),('task','destination'),('completed_epochs',1),('optimizer_steps',2)]:
        changed=dict(record);changed[key]=value;(path/'run.json').write_text(json.dumps(changed))
        assert not queue.dependency_ready(job)[0]
    (path/'run.json').write_text('{broken');assert not queue.dependency_ready(job)[0]


def test_live_verification_uses_actual_module_and_workspace_not_pid_or_substring(tmp_path,monkeypatch):
    root=tmp_path/'workspace';root.mkdir();monkeypatch.setattr(queue,'ROOT',root)
    proc=tmp_path/'proc';proc.mkdir();out=str(root/'result.json')
    for pid,argv,cwd in [(11,['python','-m',queue.MODULE,'--output',out],root),
            (12,['echo',queue.MODULE,'--output',out],root),
            (13,['python','-m','unrelated','--note',queue.MODULE,'--output',out],root),
            (14,['python','-m',queue.MODULE,'--output',out],tmp_path)]:
        p=proc/str(pid);p.mkdir();(p/'cmdline').write_bytes(b'\0'.join(s.encode() for s in argv)+b'\0')
        (p/'cwd').symlink_to(cwd,target_is_directory=True)
    result=queue.live_verifiers(proc)
    assert list(result)==[out] and [r['pid'] for r in result[out]]==[11]
