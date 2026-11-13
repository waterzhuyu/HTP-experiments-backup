from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from htp_reproduction.common import sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_codec import RhythmToken,SegmentTokens,serialize_segments
from htp_reproduction.stage2_encoded_source import EncodedSource,native_text
from htp_reproduction.stage2_task_corpus import (destination_rows,given_route_rows,original_route,
    sft_example,tokenize_rows,write_shard)
from htp_reproduction.stage2_text import (OFFICIAL_REQUEST,THINK,build_shared_tokenizer,
    legacy_answer,prepare_example)


@pytest.fixture(scope='module')
def tokenizer():return build_shared_tokenizer('/workspace/guozuyu/htp_models/Qwen3-1.7B',3)[0]


def description():
    return "Here is a summary of the user's travel information: The road sequence is <road_0><road_1><road_2>, mainly passing through A. The trip started at Monday morning 09:00, with an estimated travel time of 20 seconds. "+OFFICIAL_REQUEST


def row(variant='E3-c',view='full_native',trip=7):
    units=(SegmentTokens((0,),(RhythmToken((1,2,3,4),2),)),SegmentTokens((1,),()),
        SegmentTokens((2,),(RhythmToken((2,3,4,5),2),)))
    return dict(traj_id=trip,view=view,status='encoded',codes=[[1,2,3,4],[2,3,4,5]],
        route=[0,1,2],block_counts=[2,2],selected_points=4,match_status='matched',
        input_text=serialize_segments(units,variant=variant,num_roads=3))


@pytest.mark.parametrize('variant',['E3-b','E3-c'])
def test_generated_target_uses_actual_new_codes_with_exact_given_route(variant):
    encoded=row(variant);r=given_route_rows([7],[description()],['must-not-use-original-answer'],
        variant=variant,num_roads=3,encoded=[encoded])
    assert r[0]['answer']==encoded['input_text'] and r[0]['answer']!='must-not-use-original-answer'
    assert original_route(description(),3)==[0,1,2]
    bad=deepcopy(encoded);bad['route']=[2,1,0]
    with pytest.raises(ValueError,match='given public condition'):
        given_route_rows([7],[description()],['unused'],variant=variant,num_roads=3,encoded=[bad])
    bad=deepcopy(encoded);bad['codes'][0][0]=0
    with pytest.raises(ValueError,match='codes/text'):native_text(bad,variant=variant,num_roads=3)


def test_original_real_answer_reused_without_original_request():
    answer=legacy_answer([[1,2,3,4]],[0,0,0])
    rows=given_route_rows([7],[description()],[answer],variant='E3-a',num_roads=3)
    assert rows[0]['answer']==answer and OFFICIAL_REQUEST not in rows[0]['prompt']
    assert '<road_0><road_1><road_2>' in rows[0]['prompt']


@pytest.mark.parametrize('variant',['E3-b','E3-c'])
def test_destination_label_change_cannot_change_prompt_or_prefix_tokens(tokenizer,variant):
    encoded=row(variant,view='prefix80');failed=dict(traj_id=8,view='prefix80',status='missing_match_input',
        match_status='unmatched_disconnected',input_text='<match_failed>',codes=None,route=None)
    a=SimpleNamespace(traj_ids=np.array([7,8]),road_ids=np.array([0,2]))
    b=SimpleNamespace(traj_ids=np.array([7,8]),road_ids=np.array([1,0]))
    first=tokenize_rows(tokenizer,destination_rows([encoded,failed],a,variant=variant,num_roads=3),max_context=2000)
    second=tokenize_rows(tokenizer,destination_rows([encoded,failed],b,variant=variant,num_roads=3),max_context=2000)
    for x,y in zip(first,second,strict=True):
        assert x['prompt']==y['prompt'] and x['answer']!=y['answer']
        p=x['prefix_tokens'];assert p==y['prefix_tokens'] and x['input_ids'][:p]==y['input_ids'][:p]
    assert first[1]['match_status']=='unmatched_disconnected' and '<match_failed>' in first[1]['prompt']
    assert 'Monday' not in first[0]['prompt'] and '20 seconds' not in first[0]['prompt']


def test_batched_tokens_and_parquet_roundtrip_match_explicit_sft_boundary(tokenizer,tmp_path):
    rows=[dict(traj_id=7,prompt='Contains '+THINK+' inside a user input',answer='<road_0>',match_status='matched'),
        dict(traj_id=8,prompt='Short input',answer='<road_1>',match_status='unmatched_disconnected')]
    tokenized=tokenize_rows(tokenizer,rows,max_context=2000)
    info=write_shard(tmp_path/'chunk.parquet',tokenized)
    assert info['sha256']==sha256(tmp_path/'chunk.parquet')
    loaded=pq.read_table(tmp_path/'chunk.parquet').to_pylist()
    assert loaded==tokenized
    for row in loaded:
        assert sft_example(row)==prepare_example(tokenizer,row['prompt'],row['answer'],max_context=2000)
    with pytest.raises(ValueError,match='no truncation'):tokenize_rows(tokenizer,rows,max_context=4)
    with pytest.raises(FileExistsError):write_shard(tmp_path/'chunk.parquet',tokenized)
    loaded[0]['prefix_tokens']-=1
    with pytest.raises(ValueError):sft_example(loaded[0])


def fixture_export(tmp_path):
    root=tmp_path/'export';root.mkdir();evidence=Evidence();upstream=tmp_path/'source.json';upstream.write_text('{}');evidence.check(upstream)
    source=dict(city='porto',cfg={'num_roads':3},counts={s:1 for s in ['train','validation','test']},
        ids={s:np.array([i]) for i,s in enumerate(['train','validation','test'])},evidence=evidence)
    r=dict(kind='stage2_full_encoded_corpus',status='completed',seed=42,city='porto',variant='E3-c',view='full_native',
        counts=source['counts'],full_unique_coverage=3,num_roads=3,source_sha256=evidence.hashes.copy(),source_code_sha256={},splits={})
    for i,split in enumerate(['train','validation','test']):
        folder=root/split;folder.mkdir();path=folder/'chunk_000000.jsonl';path.write_text(json.dumps(row(trip=i))+'\n')
        r['splits'][split]=dict(status='completed',full_unique_coverage=True,expected=1,summary={'samples':1},
            chunks=[dict(path=str(path),rows=1,sha256=sha256(path))])
    (root/'run.json').write_text(json.dumps(r));return root,source,r


def test_complete_export_reader_authenticates_identity_and_detects_mutation(tmp_path):
    root,source,r=fixture_export(tmp_path)
    export=EncodedSource(root,source,variant='E3-c',view='full_native')
    assert list(export.chunks('train'))[0][0]['traj_id']==0
    path=root/'validation/chunk_000000.jsonl';path.write_text(path.read_text().replace('"traj_id": 1','"traj_id": 2'))
    with pytest.raises(ValueError,match='fingerprint'):list(export.chunks('validation'))


def test_incomplete_or_wrong_source_export_cannot_enter_task_builder(tmp_path):
    root,source,r=fixture_export(tmp_path);r['status']='running';(root/'run.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='Complete'):EncodedSource(root,source,variant='E3-c',view='full_native')
    r['status']='completed';r['source_sha256']={};(root/'run.json').write_text(json.dumps(r))
    source['evidence'].hashes.pop(str(root/'run.json'))
    with pytest.raises(ValueError,match='source chain'):EncodedSource(root,source,variant='E3-c',view='full_native')


def test_given_route_three_split_corpus_end_to_end_smoke(tmp_path,monkeypatch):
    # Tiny synthetic fixture tests the complete writer, never a formal pilot.
    import htp_reproduction.stage2_task_corpus as module
    corpus=tmp_path/'original';corpus.mkdir();splits=['train','validation','test']
    source=dict(corpus=corpus,city='porto',cfg={'num_roads':3},counts={s:2 for s in splits},
        ids={s:np.array([i*2,i*2+1]) for i,s in enumerate(splits)},evidence=Evidence(),cr={'splits':{}})
    for split in splits:
        path=corpus/f'llm_{split}_traj.parquet'
        pd.DataFrame(dict(traj_id=source['ids'][split],desc=[description()]*2,
            answer=[legacy_answer([[1,2,3,4]],[0,0,0])]*2)).to_parquet(path,index=False)
        source['cr']['splits'][split]={'parquet_sha256':sha256(path)}
    monkeypatch.setattr(module,'verified_rq_source',lambda _:source)
    args=SimpleNamespace(city='porto',variant='E3-a',task='given_route',encoded=None,labels=None,
        model='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    out=tmp_path/'task';out.mkdir();r={};module.execute(args,out,r)
    assert r['full_unique_coverage']==6 and r['formal_hypothesis_result'] is False
    for split in splits:
        assert r['splits'][split]['status']=='completed' and r['splits'][split]['samples']==2
        rows=pq.read_table(out/split/'chunk_000000.parquet').to_pylist()
        assert [x['traj_id'] for x in rows]==source['ids'][split].tolist()
        assert all(len(sft_example(x)['labels'])==len(x['input_ids']) for x in rows)
