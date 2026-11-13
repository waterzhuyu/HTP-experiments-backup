from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from htp_reproduction.common import sha256
from htp_reproduction.h1_sources import Evidence,SPLITS
from htp_reproduction.stage2_sft_data import VerifiedTaskDataset,full_epoch_update_indices,require_terminal_verification
from htp_reproduction.stage2_task_corpus import write_shard


def fixture_source(tmp_path):
    root=tmp_path/'corpus';root.mkdir();e=Evidence();r=dict(experiment_id='fixture',git_revision='fixture-rev',
        city='porto',variant='E3-a',task='given_route',counts={s:3 for s in SPLITS},full_unique_coverage=9,splits={})
    for split in SPLITS:
        (root/split).mkdir();shards=[]
        for i,ids in enumerate([[4,7],[11]]):
            rows=[dict(traj_id=t,prompt='p',answer='a',input_ids=[1,2,t],prefix_tokens=2,target_tokens=1,match_status='full_native') for t in ids]
            shards.append(write_shard(root/split/f'chunk_{i:06d}.parquet',rows));e.check(shards[-1]['path'])
        r['splits'][split]=dict(shards=shards)
    (root/'run.json').write_text(json.dumps(r));e.check(root/'run.json');v=dict(kind='stage2_task_corpus_terminal_verification',
        status='passed',source_experiment_id='fixture',source_git_revision='fixture-rev',source_run_sha256=sha256(root/'run.json'),
        **{k:r[k] for k in ['city','variant','task','full_unique_coverage']},verified_artifact_sha256=e.hashes.copy(),
        splits={s:dict(rows=3,complete_unique_ids=True,all_text_and_token_boundaries_verified=True) for s in SPLITS})
    v['splits']['train']['cost_audit_crosscheck']=dict(rows=3,all_prefix_target_context_counts_equal=True)
    path=tmp_path/'verification.json';path.write_text(json.dumps(v))
    return SimpleNamespace(path=root,evidence=e,record=r),path,v


def test_random_access_has_exact_supervision_and_bounded_cache(tmp_path):
    corpus,path,_=fixture_source(tmp_path);data=VerifiedTaskDataset(corpus,'train',path,cache_shards=1)
    assert len(data)==3 and [data.trip_id(i) for i in [2,0,1]]==[11,4,7]
    assert data[0]==dict(input_ids=[1,2,4],attention_mask=[1,1,1],labels=[-100,-100,4])
    mutated=data[0];mutated['input_ids'][0]=99;assert data[0]['input_ids'][0]==1
    assert len(data.cache)==1
    for i in [-1,3,True,0.1]:
        with pytest.raises(IndexError):data[i]


@pytest.mark.parametrize('change',[lambda v:v.update(status='running'),lambda v:v.update(source_run_sha256='wrong'),
    lambda v:v['splits']['test'].update(rows=2),lambda v:v['splits']['train'].pop('cost_audit_crosscheck'),
    lambda v:v['verified_artifact_sha256'].clear()])
def test_unverified_or_incomplete_corpus_rejected(tmp_path,change):
    corpus,path,v=fixture_source(tmp_path);change(v);path.write_text(json.dumps(v))
    with pytest.raises(ValueError):require_terminal_verification(corpus,path)


def test_modified_shard_rejected_before_loading(tmp_path):
    corpus,path,_=fixture_source(tmp_path);data=VerifiedTaskDataset(corpus,'train',path)
    shard=Path(data.shards[0]['path']);shard.write_bytes(shard.read_bytes()+b'mutation')
    with pytest.raises(ValueError,match='fingerprint'):data[0]


def test_full_epoch_has_no_duplicate_or_dropped_tail_and_reproducible_shuffle():
    first=list(full_epoch_update_indices(131,epoch=0));second=list(full_epoch_update_indices(131,epoch=1))
    assert first==list(full_epoch_update_indices(131,epoch=0)) and first!=second
    for groups in [first,second]:
        assert [len(g) for g in groups]==[64,64,3]
        assert sorted(i for g in groups for i in g)==list(range(131))
    with pytest.raises(ValueError):list(full_epoch_update_indices(131,epoch=0,seed=7))
