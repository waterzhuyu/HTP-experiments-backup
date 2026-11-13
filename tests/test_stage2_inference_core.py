from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,set_seed

from htp_reproduction.stage2_inference_core import (InferencePopulation,destination_batch,emitted_tokens,
    generate_batch,generation_capacity,generation_config,model_batch,write_prediction_shard,DESTINATION_SCHEMA)
from htp_reproduction.stage2_inference_inputs import destination_ranking
from htp_reproduction.stage2_sft_core import attach_adapters
from htp_reproduction.stage2_inference_run import validate_inference_gate
import htp_reproduction.stage2_inference_run as runner
from htp_reproduction.h1_sources import CITY_COUNTS,Evidence


class TinyTokenizer:
    eos_token_id=2
    pad_token_id=2
    def __len__(self):return 40


def tiny_model(dtype=torch.bfloat16):
    torch.manual_seed(9)
    base=Qwen3ForCausalLM(Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True,
        bos_token_id=1,eos_token_id=2,pad_token_id=2)).to(dtype=dtype)
    base.config._attn_implementation='sdpa'
    model=attach_adapters(base,list(range(32,40)),dropout=0.,checkpointing=False).eval().requires_grad_(False)
    model.config.use_cache=True
    return model


def examples():
    return [dict(traj_id=11,input_ids=[1,7,32,8,2],prefix_tokens=3,target_tokens=2),
        dict(traj_id=22,input_ids=[1,33,4,5,2],prefix_tokens=2,target_tokens=3)]


def test_real_qwen_cache_generation_preserves_prefix_and_ignores_changed_future():
    model=tiny_model();tokenizer=TinyTokenizer();rows=examples()
    config=generation_config(model,tokenizer,8);config.forced_eos_token_id=2
    batch=model_batch(rows,tokenizer,context_capacity=64,reserved_output_tokens=8,device='cpu')
    with torch.autocast('cpu',dtype=torch.bfloat16):
        set_seed(42);a=generate_batch(model,batch,config)
        changed=deepcopy(rows);changed[0].update(input_ids=[1,7,32,18,19,27,2],target_tokens=4)
        changed[1].update(input_ids=[1,33,15,2],target_tokens=2)
        second=model_batch(changed,tokenizer,context_capacity=64,reserved_output_tokens=8,device='cpu')
        set_seed(42);b=generate_batch(model,second,config)
    assert a==b and len(a)==2
    assert all(r['stopped_on_eos'] and r['generated_token_ids'][-1]==2 for r in a)
    assert all(1<=r['generated_tokens']<=8 for r in a)
    assert all(not p.requires_grad for p in model.parameters())


def test_direct_next_token_with_left_padding_matches_individual_complete_prefixes():
    model=tiny_model(torch.float32);tokenizer=TinyTokenizer();rows=examples()
    batch=model_batch(rows,tokenizer,context_capacity=64,reserved_output_tokens=1,device='cpu')
    with torch.inference_mode():
        actual=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
            position_ids=batch['position_ids'],use_cache=False,logits_to_keep=1).logits[:,0]
        separate=[]
        for row in rows:
            ids=torch.tensor([row['input_ids'][:row['prefix_tokens']]])
            separate.append(model(input_ids=ids,use_cache=False).logits[0,-1])
    torch.testing.assert_close(actual,torch.stack(separate),rtol=1e-5,atol=1e-6)
    road_ids=list(range(32,40));ranked=destination_batch(model,batch,road_ids)
    expected=destination_ranking(actual,road_ids)
    assert ranked==expected and all(len(ids)==5 for ids in ranked['top_road_ids'])


def test_eos_padding_and_unfinished_generation_are_kept_distinct():
    assert emitted_tokens([9,8,3,2,2],eos_ids=[2,3],pad_id=2,capacity=5)==dict(
        generated_token_ids=[9,8,3],generated_tokens=3,stopped_on_eos=True,hit_generation_cap=False,stop_token_id=3)
    r=emitted_tokens([9,8,7,6,5],eos_ids=[2,3],pad_id=2,capacity=5)
    assert r['hit_generation_cap'] and not r['stopped_on_eos'] and r['generated_tokens']==5
    for ids in [[],[9,8],[9,2,8],[9]*6]:
        with pytest.raises(ValueError):emitted_tokens(ids,eos_ids=[2,3],pad_id=2,capacity=5)
    assert generation_capacity([204,821,816,204,751,751])==1024
    with pytest.raises(ValueError):generation_capacity([821])


def corpus_fixture(tmp_path):
    def check(path,digest):assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    rows=[dict(traj_id=i,input_ids=[1,9,7,2],prefix_tokens=2,target_tokens=2,match_status='full_native',
        prompt="Here is a summary of the user's travel information: The road sequence is <road_1><road_2>, mainly passing through test")
        for i in [55,11,44,22,33]]
    shards=[]
    for j,subset in enumerate([rows[:3],rows[3:]]):
        path=tmp_path/f'shard{j}.parquet';pq.write_table(pa.Table.from_pylist(subset),path)
        shards.append(dict(path=str(path),rows=len(subset),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return SimpleNamespace(record=dict(task='given_route',num_roads=6,splits={'validation':{'shards':shards}}),
        source={'ids':{'validation':np.array([11,22,33,44,55])}},evidence=SimpleNamespace(check=check))


def test_population_reorders_all_ids_and_keeps_tail_but_rejects_missing_or_duplicate(tmp_path):
    corpus=corpus_fixture(tmp_path);population=InferencePopulation(corpus,'validation')
    batches=list(population.batches(2))
    assert [[r['traj_id'] for r in rows] for rows in batches]==[[11,22],[33,44],[55]]
    assert all(r['given_route']==[1,2] and 'prompt' not in r for rows in batches for r in rows)
    with pytest.raises(ValueError):InferencePopulation(corpus,'train')
    corpus.source['ids']['validation']=np.array([11,22,33,44])
    with pytest.raises(ValueError,match='Full unique'):InferencePopulation(corpus,'validation')
    corpus.source['ids']['validation']=np.array([11,22,33,44,55]);shard=corpus.record['splits']['validation']['shards'][0]
    table=pq.read_table(shard['path']).to_pylist();table[0]['traj_id']=11;pq.write_table(pa.Table.from_pylist(table),shard['path'])
    shard['sha256']=hashlib.sha256(Path(shard['path']).read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='Full unique'):InferencePopulation(corpus,'validation')


def test_atomic_prediction_shard_keeps_failed_prefix_without_overwriting(tmp_path):
    row=dict(traj_id=5,prefix_tokens=2,match_status='missing_match_input',top_road_ids=[0,1,2,3,4],
        conditional_road_log_probs=[-2.]*5,road_probability_mass=.2,unconstrained_top1_is_road=False)
    path=tmp_path/'predictions.parquet';write_prediction_shard(path,[row],DESTINATION_SCHEMA)
    assert pq.read_table(path).to_pylist()==[row]
    before=path.read_bytes()
    with pytest.raises(FileExistsError):write_prediction_shard(path,[dict(row,traj_id=6)],DESTINATION_SCHEMA)
    assert path.read_bytes()==before


def test_inference_gate_rejects_other_run_partial_or_failed_load(tmp_path):
    record=dict(experiment_id='full_run',git_revision='trained',city='chengdu',variant='E3-a',task='given_route')
    gate=dict(kind='stage2_sft_terminal_verification',status='passed',sft_run=str(tmp_path.resolve()),
        source_experiment_id='full_run',source_git_revision='trained',source_run_sha256='verified',
        city='chengdu',variant='E3-a',task='given_route',synthetic_probe={'finite_logits':True},
        training_audit={'final_adapter_equals_epoch2':True})
    validate_inference_gate(gate,record,tmp_path,'verified')
    for key,value in [('status','failed'),('source_run_sha256','changed'),('task','destination'),
            ('synthetic_probe',{'finite_logits':False}),('training_audit',{})]:
        broken=dict(gate);broken[key]=value
        with pytest.raises(ValueError):validate_inference_gate(broken,record,tmp_path,'verified')


def test_cap_uses_only_authenticated_full_train_statistics_for_all_variants(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    for city,values in [('chengdu',[204,821,816]),('porto',[204,751,751])]:
        root=tmp_path/'artifacts/stage2_text'/f'stage2_{city}_full_train_token_budget_seed42_attempt1';root.mkdir(parents=True)
        path=root/'run.json'
        r=dict(kind='stage2_full_train_text_budget_audit',status='completed',city=city,full_train_only=True,
            samples=CITY_COUNTS[city]['train'],experiment_id=root.name,
            variants={v:{'target_tokens':{'max':n}} for v,n in zip(['E3-a','E3-b','E3-c'],values)})
        path.write_text(json.dumps(r));check=tmp_path/'artifacts/checks'/f'stage2_{city}_token_budget_terminal_verification_attempt1.json'
        check.parent.mkdir(exist_ok=True);check.write_text(json.dumps(dict(kind='stage2_token_budget_terminal_verification',
            status='passed',source_run_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_experiment_id=root.name)))
    cap,details=runner.full_train_generation_cap(Evidence())
    assert cap==1024 and len(details['sources'])==6 and details['no_validation_or_test_lengths_used']
    r['variants']['E3-c']['target_tokens']['max']=10;path.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='exact terminal'):runner.full_train_generation_cap(Evidence())
