import json
from pathlib import Path

from htp_reproduction.h1_sources import CITY_COUNTS
import htp_reproduction.queue_stage2_encoding as queue


def test_queue_has_ten_unique_exports_but_never_recreates_existing_native_baseline(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'ROOT',tmp_path);jobs=queue.jobs()
    assert len(jobs)==len({j['experiment_id'] for j in jobs})==10
    assert [(j['variant'],j['view']) for j in jobs[:2]]==[('E3-a','prefix80')]*2
    assert not any(j['variant']=='E3-a' and j['view']=='full_native' for j in jobs)
    assert all(j['output'].startswith(str(tmp_path)) for j in jobs)


def test_matching_and_model_require_real_completed_full_contract(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'ROOT',tmp_path);job=queue.jobs()[0]
    assert queue.dependency_ready(job)==(False,'waiting_tokenizer_start')
    t=Path(job['tokenizer']);t.mkdir(parents=True)
    model=dict(status='running',city='chengdu',completed_epochs=100,seed=42)
    (t/'run.json').write_text(json.dumps(model))
    assert queue.dependency_ready(job)==(False,'tokenizer_running')
    model['status']='completed';(t/'run.json').write_text(json.dumps(model))
    assert queue.dependency_ready(job)==(False,'waiting_matching_start')
    m=Path(job['matching']);m.mkdir(parents=True);counts=CITY_COUNTS['chengdu']
    match=dict(kind='stage2_matching_full-prefix',status='completed',city='chengdu',seed=42,view='prefix80',counts=counts,
        splits={s:dict(status='completed',samples=n,unique_full_coverage=True) for s,n in counts.items()})
    (m/'run.json').write_text(json.dumps(match));assert queue.dependency_ready(job)[0]
    match['splits']['test']['samples']-=1;(m/'run.json').write_text(json.dumps(match))
    assert queue.dependency_ready(job)==(False,'matching_terminal_contract_mismatch')


def test_native_new_tokenizer_not_released_by_old_baseline_or_partial_model(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'ROOT',tmp_path);job=queue.jobs()[2];t=Path(job['tokenizer']);t.mkdir(parents=True)
    model=dict(status='completed',city='chengdu',completed_epochs=100,seed=42,kind='old_original_rq',variant='E3-c')
    (t/'run.json').write_text(json.dumps(model))
    assert queue.dependency_ready(job)==(False,'tokenizer_kind_or_variant_mismatch')
    model['kind']='stage2_full_tokenizer_training';(t/'run.json').write_text(json.dumps(model))
    assert queue.dependency_ready(job)[0]
    model['completed_epochs']=99;(t/'run.json').write_text(json.dumps(model))
    assert queue.dependency_ready(job)==(False,'tokenizer_terminal_contract_mismatch')
