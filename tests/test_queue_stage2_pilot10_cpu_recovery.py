from pathlib import Path
import json
import pytest
from htp_reproduction import queue_stage2_pilot10_cpu_recovery as q
from htp_reproduction import queue_stage2_pilot10_cpu as previous


def review_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'ROOT',tmp_path)
    failed=Path('artifacts/checks/stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt1.json')
    queue=Path('artifacts/queues/stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt1')
    old=Path('artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt1/runtime/state.json')
    for p,value in [(failed,{'status':'failed','error':'Pilot selection missing from training provenance'}),(old,{'status':'stopped_requires_review','launches':[{}]}),(queue/'launch.json',{}),(queue/'worker.log',{})]:
        (tmp_path/p).parent.mkdir(parents=True,exist_ok=True);(tmp_path/p).write_text(json.dumps(value))
    r=dict(kind='explicit_pilot10_cpu_failure_review',failed_experiment_id=failed.stem,replacement_experiment_id=failed.stem.replace('attempt1','attempt2'),failed_output=str(failed),failed_worker_queue=str(queue),stopped_queue_state=str(old),files_sha256={str(p):q.sha256(tmp_path/p) for p in [failed,old,queue/'launch.json',queue/'worker.log']})
    (tmp_path/q.REVIEW).parent.mkdir(parents=True);(tmp_path/q.REVIEW).write_text(json.dumps(r))
    monkeypatch.setattr(q,'processes',lambda root:[])
    return r


def test_only_reviewed_model_is_new_attempt_and_dependencies(tmp_path):
    old=previous.jobs(tmp_path);new=q.jobs(tmp_path)
    assert len(new)==66
    a=old[0]['experiment_id'];b=new[0]['experiment_id'];assert a.endswith('attempt1') and b.endswith('attempt2')
    for x,y in zip(old,new):
        if x['stage']=='model' and x['city']=='chengdu' and x['variant']=='E3-c':continue
        assert x['output']==y['output']
        assert y['dependencies']==[b if n==a else n for n in x['dependencies']]
    assert q.REVIEW in q.source_paths()


def test_historical_exception_exact_and_new_failure_still_blocks(tmp_path,monkeypatch):
    r=review_fixture(tmp_path,monkeypatch);j=q.jobs(tmp_path)[0]
    assert len(previous.history(j))==2 and q.history(j)==[]
    Path(j['queue']).mkdir(parents=True);Path(j['output']).write_text('{}')
    assert set(q.history(j))=={j['output'],j['queue']}
    extra=Path(j['output'].replace('attempt2','attempt3'));extra.write_text('{}')
    assert str(extra) in q.history(j)
    (tmp_path/r['failed_worker_queue']/'worker.log').write_text('changed')
    with pytest.raises(ValueError,match='evidence changed'):q.history(j)


def test_reviewed_live_process_rejected(tmp_path,monkeypatch):
    r=review_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(q,'processes',lambda root:[{'output':str(tmp_path/r['failed_output'])}])
    with pytest.raises(ValueError,match='real argv'):q.history(q.jobs(tmp_path)[0])
