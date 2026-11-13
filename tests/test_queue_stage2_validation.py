from copy import deepcopy
import json
from pathlib import Path

import pytest

from htp_reproduction import queue_stage2_validation as q
from htp_reproduction.stage2_sft_core import CONFIG
from htp_reproduction.stage2_sft_run import update_budget


def write(path,record):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(record))


def chain(job):
    n=q.CITY_COUNTS[job['city']]['train'];count=q.CITY_COUNTS[job['city']]['validation']
    sft=dict(kind='stage2_full_task_sft',status='completed',mode='full',seed=42,city=job['city'],variant=job['variant'],task=job['task'],
        full_training_completed=True,engineering_only=False,completed_epochs=2,full_train_rows=n,
        optimizer_steps=update_budget(n)['total_updates'],config=deepcopy(CONFIG),budget=update_budget(n),git_revision='fixture',
        engineering_gate={'passed':True},experiment_id=Path(job['sft_run']).name)
    sft_path=Path(job['sft_run'])/'run.json';write(sft_path,sft)
    verification=dict(kind='stage2_sft_terminal_verification',status='passed',sft_run=job['sft_run'],
        source_experiment_id=sft['experiment_id'],source_git_revision='fixture',source_run_sha256=q.sha256(sft_path),
        city=job['city'],variant=job['variant'],task=job['task'],synthetic_probe={'finite_logits':True},
        training_audit={'final_adapter_equals_epoch2':True})
    write(job['verification'],verification)
    raw=dict(kind='stage2_full_task_inference',status='completed',seed=42,split='validation',city=job['city'],
        variant=job['variant'],task=job['task'],completed_samples=count,requested_unique_samples=count,full_unique_coverage=True,
        experiment_id=Path(job['inference_run']).name,git_revision='inference_fixture',sft_run=job['sft_run'],
        verification=job['verification'],source_sft_run_sha256=q.sha256(sft_path),terminal_verification_sha256=q.sha256(job['verification']))
    raw_path=Path(job['inference_run'])/'run.json';write(raw_path,raw)
    decoded=dict(kind='stage2_full_generated_gps_decode',status='completed',seed=42,split='validation',city=job['city'],
        variant=job['variant'],task=job['task'],completed_samples=count,requested_unique_samples=count,full_unique_coverage=True,
        inference_run=job['inference_run'],source_inference_run_sha256=q.sha256(raw_path),source_inference_id=raw['experiment_id'],
        source_inference_git='inference_fixture',decoded_samples=count)
    write(Path(job['decode_run'])/'run.json',decoded)
    return sft,verification,raw,decoded


def select(root,stage):return next(j for j in q.jobs(root) if j['stage']==stage)


def test_matrix_is_all_twelve_complete_val_tasks_with_no_test_dispatch(tmp_path):
    jobs=q.jobs(tmp_path);assert len(jobs)==30 and len({j['output'] for j in jobs})==30
    assert len({(j['city'],j['variant'],j['task']) for j in jobs})==12
    assert sum(j['stage']=='inference' for j in jobs)==12
    assert sum(j['stage']=='decode' for j in jobs)==6
    assert sum('evaluation' in j['stage'] for j in jobs)==12
    for j in jobs:
        cmd=q.command(j,2 if j['stage']=='inference' else None)
        assert j['split']=='validation' and 'full_validation_' in j['output']
        assert 'test' not in cmd and cmd[cmd.index('--output')+1]==j['output']
        if j['stage']=='inference':assert cmd[cmd.index('--split')+1]=='validation'
        else:assert '--gpu' not in cmd
        forbidden=dict(j,split='test');assert not q.readiness(forbidden)[0]
        with pytest.raises(ValueError,match='TEST'):q.command(forbidden,2 if j['stage']=='inference' else None)


@pytest.mark.parametrize('stage',list(q.MODULES))
def test_exact_own_complete_chain_releases_stage(tmp_path,stage):
    job=select(tmp_path,stage);assert not q.readiness(job)[0]
    chain(job);assert q.readiness(job)[0]
    write(Path(job['sft_run'])/'run.json',{'replacement':'not the verified model'})
    assert not q.readiness(job)[0]


@pytest.mark.parametrize('change',[{'status':'running'},{'status':'failed'},{'source_run_sha256':'wrong'},
    {'source_experiment_id':'different'},{'variant':'E3-b'},{'synthetic_probe':{'finite_logits':False}},
    {'training_audit':{'final_adapter_equals_epoch2':False}}])
def test_status_alone_never_replaces_passed_exact_model_load_gate(tmp_path,change):
    job=select(tmp_path,'inference');_,v,_,_=chain(job);v.update(change);write(job['verification'],v)
    assert not q.readiness(job)[0]


@pytest.mark.parametrize('stage',['decode','destination_evaluation'])
@pytest.mark.parametrize('change',[{'status':'running'},{'status':'failed'},{'completed_samples':64},{'split':'test'},
    {'full_unique_coverage':False},{'source_sft_run_sha256':'wrong'},{'terminal_verification_sha256':'wrong'}])
def test_downstream_cannot_score_partial_or_test_or_wrong_model(tmp_path,stage,change):
    job=select(tmp_path,stage);_,_,raw,_=chain(job);raw.update(change);write(Path(job['inference_run'])/'run.json',raw)
    assert not q.readiness(job)[0]


def test_generation_evaluation_waits_for_own_complete_decode_but_keeps_all_failures(tmp_path):
    job=select(tmp_path,'generation_evaluation');_,_,_,decoded=chain(job)
    p=Path(job['decode_run'])/'run.json';decoded['source_inference_run_sha256']='wrong';write(p,decoded)
    assert not q.readiness(job)[0]
    _,_,_,decoded=chain(job);decoded['status']='running';write(p,decoded);assert not q.readiness(job)[0]
    decoded['status']='completed';decoded['decoded_samples']=0;decoded['metrics']=None
    decoded['statuses']={'invalid_generation':decoded['requested_unique_samples']};write(p,decoded)
    # All failed generations still need a full-population coverage/metrics report.
    assert q.readiness(job)[0]


def test_malformed_or_cross_task_dependencies_wait(tmp_path):
    job=select(tmp_path,'decode');chain(job)
    assert not q.readiness(dict(job,task='destination'))[0]
    (Path(job['inference_run'])/'run.json').write_text('{broken')
    assert not q.readiness(job)[0]


def test_duplicate_launch_and_cpu_gpu_misrouting_are_rejected(tmp_path,monkeypatch):
    job=select(tmp_path,'inference');monkeypatch.setattr(q,'revision',lambda:'fixture')
    monkeypatch.setattr(q,'processes',lambda:[dict(output=job['output'])])
    monkeypatch.setattr(q.subprocess,'Popen',lambda *a,**kw:pytest.fail('duplicate process launched'))
    with pytest.raises(RuntimeError,match='Existing'):q.launch(job,0,{'launches':[]},{})
    with pytest.raises(ValueError):q.command(job)
    with pytest.raises(ValueError):q.command(select(tmp_path,'decode'),0)
    monkeypatch.setattr(q,'processes',lambda:[])
    Path(job['queue'].replace('attempt1','attempt0')).mkdir(parents=True)
    with pytest.raises(RuntimeError,match='Existing'):q.launch(job,0,{'launches':[]},{})


def test_pins_include_all_worker_and_scheduler_contracts():
    assert set(q.SCHEDULER_SOURCES+q.INFERENCE_SOURCES+q.DECODE_SOURCES+q.GENERATION_SOURCES+q.DESTINATION_SOURCES).issubset(q.SOURCES)
    assert all((q.ROOT/name).is_file() for name in q.SOURCES)
