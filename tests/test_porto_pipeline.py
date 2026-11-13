import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from htp_reproduction import queue_porto_after_rq as q, subset_corpus as subset
from htp_reproduction.common import dump_json,sha256
from htp_reproduction.queue_chengdu_downstream import layout,steps,validate_full_sft


def full_rq():
    return dict(status='completed',city='porto',seed=42,world_size=4,smoke_steps=0,
        training_dataset_rows=513770,completed_epochs=100,optimizer_steps=25100,effective_batch=2048)


@pytest.mark.parametrize('change',[dict(completed_epochs=99),dict(optimizer_steps=25099),
    dict(training_dataset_rows=64),dict(seed=43),dict(world_size=1),dict(status='running')])
def test_incomplete_rq_cannot_start_corpus(change):
    r=full_rq();q.validate_rq(r,dict(exit_code=0));r.update(change)
    with pytest.raises(ValueError):q.validate_rq(r,dict(exit_code=0))


@pytest.mark.parametrize('launch',[{},dict(exit_code=1)])
def test_successful_run_requires_successful_rq_launcher(launch):
    with pytest.raises(ValueError):q.validate_rq(full_rq(),launch)


def test_city_specific_full_budget_and_paths():
    from test_downstream_queue import completed_sft
    ch=completed_sft();validate_full_sft(ch)
    po=copy.deepcopy(ch);po.update(city='porto',train_rows=513770,global_step=16056)
    validate_full_sft(po,'porto')
    with pytest.raises(ValueError):validate_full_sft(po)
    po['global_step']=16142
    with pytest.raises(ValueError):validate_full_sft(po,'porto')
    assert set(layout('porto').values()).isdisjoint(layout('chengdu').values())
    assert all('chengdu' not in str(s) for s in steps('porto'))


def test_unknown_or_failed_attempt_never_starts_another_child(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    monkeypatch.setattr(q.subprocess,'run',lambda *a,**k:pytest.fail('Must not launch a child'))
    queue=q.Queue(tmp_path/'state.json');out=tmp_path/'out';out.mkdir()
    with pytest.raises(FileExistsError):queue.gpu('x',out,[],tmp_path/'meta',tmp_path/'log')
    dump_json(out/'run.json',dict(status='running'))
    with pytest.raises(ValueError):queue.gpu('x',out,[],tmp_path/'meta',tmp_path/'log')
    dump_json(out/'run.json',dict(status='failed'))
    with pytest.raises(ValueError):queue.cpu('x','subset_corpus',[],out/'run.json',success='completed',output=out)
    dump_json(out/'run.json',dict(status='completed'))
    with pytest.raises(ValueError):queue.gpu('x',out,[],tmp_path/'meta',tmp_path/'log')


def test_cpu_result_with_unknown_launcher_cannot_be_reused(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    dump_json(tmp_path/'check.json',dict(status='passed'))
    dump_json(tmp_path/'artifacts/launches/check.json',dict(status='running'))
    with pytest.raises(ValueError):q.Queue(tmp_path/'state.json').cpu('check','verify_stage1',[],tmp_path/'check.json')


def test_gpu_waits_for_idle_and_preserves_failed_launch(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    observations=iter(['0, 101, 0\n1, 1, 2\n','0, 100, 1\n1, 1, 2\n'])
    monkeypatch.setattr(q.subprocess,'check_output',lambda *a,**k:next(observations))
    sleeps=[];monkeypatch.setattr(q.time,'sleep',lambda s:sleeps.append(s))
    out=tmp_path/'out';meta=tmp_path/'meta.json';calls=[]
    def launch(command,**kwargs):
        calls.append(command);dump_json(meta,dict(exit_code=1))
        dump_json(out/'run.json',dict(status='failed'));return SimpleNamespace(returncode=1)
    monkeypatch.setattr(q.subprocess,'run',launch)
    with pytest.raises(ValueError):q.Queue(tmp_path/'state.json').gpu('x',out,['launcher'],meta,tmp_path/'log')
    assert sleeps==[30] and calls==[['launcher','--gpus','0']]


def test_subset_keeps_exact_strings_ids_and_sha_checks(tmp_path,monkeypatch):
    monkeypatch.setattr(subset,'revision',lambda:'test-revision')
    source=tmp_path/'source';source.mkdir();splits={};frames={}
    for i,split in enumerate(['train','validation','test']):
        frame=pd.DataFrame(dict(traj_id=[i*10+j for j in range(4)],desc=['d0','d1','d2','d3'],
            answer=['<p>a0b1c2d3</p>']*4));frames[split]=frame
        path=source/f'llm_{split}_traj.parquet';frame.to_parquet(path,index=False)
        splits[split]=dict(samples=4,parquet_sha256=sha256(path))
    record=dict(status='completed',kind='official_frozen_corpus',smoke_rows=0,seed=42,city='porto',
        source_run='full-rq',checkpoint_sha256='ckpt',source_training_revision='rq-rev',git_revision='corpus-rev',
        config={},splits=splits)
    dump_json(source/'run.json',record)
    args=SimpleNamespace(source=source,output=tmp_path/'subset',experiment_id='engineering',rows=2)
    subset.run(args);r=json.loads((args.output/'run.json').read_text());assert r['smoke_rows']==2
    for split in splits:
        path=args.output/f'llm_{split}_traj.parquet'
        pd.testing.assert_frame_equal(pd.read_parquet(path),frames[split].iloc[:2])
        assert r['splits'][split]['parquet_sha256']==sha256(path)
    # Changed source, same declared population: hash guard must stop before copying.
    frames['train'].assign(answer='changed').to_parquet(source/'llm_train_traj.parquet',index=False)
    args.output=tmp_path/'changed'
    with pytest.raises(ValueError,match='Source parquet changed'):subset.run(args)
    assert json.loads((args.output/'run.json').read_text())['status']=='failed'


@pytest.mark.parametrize('ids',[[1,1,2],[2,1,3],[1]])
def test_subset_rejects_duplicate_unsorted_or_insufficient_ids(ids):
    with pytest.raises(ValueError):subset.select_rows(pd.DataFrame(dict(traj_id=ids)),2)
