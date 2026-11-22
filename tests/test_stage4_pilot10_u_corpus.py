import json
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage4_pilot10_u_corpus import prompts_and_targets, write_task_group
from htp_reproduction.stage2_text import assistant_prefix
from test_stage2_task_corpus import tokenizer


def test_class_label_does_not_change_public_prompt():
    batch=[(4,'observed RQ tokens','full_native','9'*64)]
    a,_=prompts_and_targets('porto','travel_type',batch,[2],num_roads=10,classes=[0,2,3])
    b,_=prompts_and_targets('porto','travel_type',batch,[3],num_roads=10,classes=[0,2,3])
    assert a[0]['prompt']==b[0]['prompt'] and (a[0]['answer'],b[0]['answer'])==('2','3')
    with pytest.raises(ValueError,match='Undeclared'):
        prompts_and_targets('porto','travel_type',batch,[5],num_roads=10,classes=[0,2,3])


def test_exact_next_road_mask_and_candidate_contributes_to_all_requested_rows(tmp_path,tokenizer,monkeypatch):
    base=dict(view='prefix80',selected_points=20,status='missing_match_input',match_status='unmatched_no_candidate',
              route=None,input_text='<match_failed>',codes=None,length_bits=None,block_counts=None,block_duration_s=None)
    raw=[dict(base,traj_id=i,selected_input_sha256=str(i)*64) for i in [1,2]]
    known=dict(values={'validation':{'next_road':np.array([1,-1])}},
               next_road={'validation':dict(selected_input_sha256=np.array([b'1'*64,b'2'*64]))})
    monkeypatch.setattr('htp_reproduction.stage4_pilot10_u_corpus.encoded_chunks',lambda *_:iter([raw]))
    a=SimpleNamespace(city='chengdu',variant='E3-a',tokenizer=tokenizer,capacity=4096)
    out=tmp_path/'u'
    run={'num_roads':3,'splits':{'validation':{}}}
    write_task_group(a,out,run,Evidence(),np.array([1,2]),known,(tmp_path,{}),[0,1],view='prefix80',role='validation')
    scope=json.loads((out/'run.json').read_text())['splits']['validation']['next_road']
    assert (scope['requested'],scope['eligible'],scope['unsupported'])==(2,1,1)
    first=pq.read_table(scope['shards'][0]['path']).to_pylist()[0]
    exempt=pq.read_table(scope['unsupported_shards'][0]['path']).to_pylist()[0]
    assert first['traj_id']==1 and first['answer']=='<road_1>' and first['target_tokens']==2
    assert exempt['traj_id']==2 and 'answer' not in exempt and exempt['reason']=='no_observed_successor_road'
    assert exempt['input_ids']==tokenizer.encode(assistant_prefix(exempt['prompt']),add_special_tokens=True)
    assert first['prompt']==exempt['prompt']
