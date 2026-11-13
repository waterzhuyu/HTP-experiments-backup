from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM,load_upstream
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage2_encode_run import (export_chunk,inference_groups,new_summary,add_summary,
    write_encoded_chunk,codebook_statistics)
from htp_reproduction.stage2_model_source import (load_terminal_tokenizer,strict_fp32_state,
    validate_epochs,validate_terminal_record)
from htp_reproduction.stage2_native_encode import encode_native_batch
from htp_reproduction.stage2_prefix import encode_prefix_batch
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE

load_upstream()
from model.rqvae import RQVAE


@pytest.fixture(scope='module')
def models():
    cfg=yaml.safe_load((UPSTREAM/'config/porto/stage1_config.yaml').read_text());cfg['num_roads']=3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);base=RQVAE(cfg,torch.randn(3,128)).eval().requires_grad_(False)
    return base,Stage2BlockRQVAE(base).eval().requires_grad_(False),cfg


def data(trip_id=7,length=23):
    t=np.arange(length,dtype=np.float64);raw=np.column_stack((-8.66+t*.0001,41.15+t*.0001))
    view=make_gps_view(trip_id,raw,t*15,view='prefix80');n=len(view.lonlat)
    route=[0,1,2] if n>3 else [0];occ=[0]*min(n,3)+[2]*max(0,n-3)
    match=dict(traj_id=trip_id,view='prefix80',status='matched',selected_input_sha256=view.input_sha256,
        selected_points=n,native_length=length,native_indices=view.native_indices.tolist(),
        cpath=route,opath=[route[i] for i in occ],occurrence=occ)
    native=dict(record=dict(traj_id=trip_id,path=route,gps_seq=view.lonlat.copy(),time_seq=view.timestamps_s.copy()),occurrence=occ)
    return view,match,native


def terminal_record():
    return dict(kind='stage2_full_tokenizer_training',status='completed',city='porto',variant='E3-c',
        seed=42,epochs=100,completed_epochs=100,effective_batch=2048,logical_rank_batch=512,
        logical_ranks_per_update=4,training_dataset_rows=513770,full_train_population_verified=513770,
        optimizer_steps=25100,expected_optimizer_steps=25100,precision='BF16 autocast, FP32 parameters',
        git_revision='test-only-metadata-fixture',checkpoint_sha256='test-only-no-checkpoint')


@pytest.mark.parametrize('change',[{'status':'running'},{'status':'failed'},{'seed':43},{'completed_epochs':99},
    {'training_dataset_rows':1024},{'optimizer_steps':25099},{'effective_batch':64},{'variant':'E3-b'},
    {'kind':'stage2_gpu_engineering_check'},{'checkpoint_sha256':None}])
def test_intermediate_or_wrong_training_record_rejected(change):
    good=terminal_record();validate_terminal_record(good,city='porto',variant='E3-c',train_rows=513770)
    good.update(change)
    with pytest.raises(ValueError):validate_terminal_record(good,city='porto',variant='E3-c',train_rows=513770)


def test_all_epoch_population_budget_and_finite_metrics_required():
    epochs=[dict(epoch=i,optimizer_steps=i*251,exact_unique_trips=513770,
        loss=1.,recon_loss=.9,quant_loss=.1,epoch_seconds=2000.,lr=.0001) for i in range(1,101)]
    validate_epochs(epochs,train_rows=513770)
    for bad in [epochs[:-1],epochs[:50]+epochs[51:]]:
        with pytest.raises(ValueError):validate_epochs(bad,train_rows=513770)
    epochs[0]['exact_unique_trips']-=1
    with pytest.raises(ValueError):validate_epochs(epochs,train_rows=513770)
    epochs[0]['exact_unique_trips']+=1;epochs[-1]['loss']=float('nan')
    with pytest.raises(ValueError):validate_epochs(epochs,train_rows=513770)


def test_live_model_refused_before_reading_corpus(tmp_path):
    (tmp_path/'run.json').write_text(json.dumps(dict(kind='stage2_full_tokenizer_training',status='running')))
    with pytest.raises(ValueError,match='Completed'):
        load_terminal_tokenizer('/absent',variant='E3-c',tokenizer_path=tmp_path)


def test_state_loader_rejects_nonfinite_half_or_wrong_shapes():
    model=torch.nn.Linear(2,3);state=deepcopy(model.state_dict());strict_fp32_state(model,state)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    for bad in [{k:v.half() for k,v in state.items()},dict(state,weight=torch.full_like(state['weight'],float('nan')))]:
        with pytest.raises(ValueError,match='Finite FP32'):strict_fp32_state(model,bad)
    with pytest.raises(RuntimeError):strict_fp32_state(model,dict(state,weight=torch.zeros(2,2)))


@pytest.mark.parametrize('variant',['E3-b','E3-c'])
def test_native_and_prefix_same_selected_gps_produce_same_real_codes_without_targets(models,variant):
    _,model,cfg=models;v,m,native=data();v2,m2,native2=data(8,2)
    hits=[b.codebook_hit.clone() for b in model.backbone.rq_quant.codebooks];rng=torch.get_rng_state().clone()
    actual=encode_native_batch(model,[native,native2],variant=variant,mbr=cfg['mbr'],num_roads=3)
    reference=encode_prefix_batch(model,[v,v2],[m,m2],variant=variant,mbr=cfg['mbr'],num_roads=3)
    for a,b in zip(actual,reference,strict=True):
        for key in ['codes','route','block_counts','selected_points','input_text']:assert a[key]==b[key]
    native['record'].update(percent_dist=[999]*len(v.lonlat),dxy=np.full_like(v.lonlat,999),destination_label=2)
    assert encode_native_batch(model,[native,native2],variant=variant,mbr=cfg['mbr'],num_roads=3)==actual
    assert torch.equal(rng,torch.get_rng_state())
    for book,saved in zip(model.backbone.rq_quant.codebooks,hits,strict=True):assert torch.equal(book.codebook_hit,saved)


def test_memory_grouping_uses_full_trip_attention_not_only_short_blocks():
    stats=[(1400,175,8)]*3+[(4,1,4)]*17
    groups=inference_groups(stats)
    assert groups[:3]==[[0],[1],[2]] and [i for g in groups for i in g]==list(range(len(stats)))
    assert max(map(len,groups))<=16
    with pytest.raises(ValueError,match='no sample dropping'):inference_groups([(1500,188,8)])
    assert inference_groups([(0,0,0)]*20)==[list(range(16)),list(range(16,20))]


def test_codebook_statistics_separates_no_matching_input_from_code_collapse():
    empty,collapsed,balanced=codebook_statistics([[0]*4,[0,3,0,0],[2,2,0,0]])
    assert empty['perplexity'] is None and empty['used_codes']==0
    assert collapsed['perplexity']==1 and collapsed['maximum_code_share']==1
    assert balanced['perplexity']==pytest.approx(2) and balanced['maximum_code_share']==.5


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_prefix_export_keeps_failed_trip_and_uses_actual_codes(models,tmp_path,variant):
    base,block,cfg=models;model=base if variant=='E3-a' else block
    v,m,_=data();failed,fm,_=data(8,5);fm.update(status='unmatched_disconnected',cpath=[])
    rows=export_chunk(model,([v,failed],[m,fm]),view='prefix80',variant=variant,cfg=cfg)
    assert rows[1]['input_text']=='<match_failed>' and rows[1]['codes'] is None
    assert rows[0]['codes'] and rows[0]['input_text']
    summary=new_summary();add_summary(summary,rows)
    assert summary['samples']==2 and summary['encoded']==1 and summary['missing_match_input']==1
    assert all(sum(h)==len(rows[0]['codes']) for h in summary['codebook_hits'])
    artifact=write_encoded_chunk(tmp_path/'chunk.jsonl',rows,[7,8])
    assert artifact['rows']==2 and len(artifact['sha256'])==64
    assert [json.loads(s)['traj_id'] for s in (tmp_path/'chunk.jsonl').read_text().splitlines()]==[7,8]
    with pytest.raises(FileExistsError):write_encoded_chunk(tmp_path/'chunk.jsonl',rows,[7,8])
    with pytest.raises(ValueError,match='trip order'):write_encoded_chunk(tmp_path/'bad.jsonl',rows,[8,7])


def test_prefix_full_three_split_export_smoke_with_synthetic_authenticated_inputs(models,tmp_path,monkeypatch):
    # Synthetic unit smoke: never labeled as an actual completed experimental run.
    import htp_reproduction.stage2_encode_run as runner
    _,model,cfg=models;matching=tmp_path/'matching';matching.mkdir()
    splits=['train','validation','test'];expected={s:np.array([10+2*i,11+2*i]) for i,s in enumerate(splits)}
    (matching/'run.json').write_text(json.dumps(dict(status='completed',splits={s:dict(statuses={'matched':1,'unmatched_disconnected':1}) for s in splits})))
    source=dict(cfg=cfg,city='porto',counts={s:2 for s in splits},ids=expected,evidence=Evidence())
    monkeypatch.setattr(runner,'load_terminal_tokenizer',lambda *a,**k:(model,source,{'test_fixture':True}))
    def batches(corpus,path,split):
        ids=expected[split];v,m,_=data(int(ids[0]));f,fm,_=data(int(ids[1]),5);fm.update(status='unmatched_disconnected',cpath=[])
        yield [v,f],[m,fm]
    monkeypatch.setattr(runner,'verified_prefix_batches',batches)
    args=SimpleNamespace(city='porto',variant='E3-c',view='prefix80',matching=matching,tokenizer=None,gpu=None)
    out=tmp_path/'output';out.mkdir();r={};runner.execute(args,out,r)
    assert r['full_unique_coverage']==6 and r['formal_hypothesis_result'] is False
    for split in splits:
        assert r['splits'][split]['full_unique_coverage']
        assert r['splits'][split]['summary']['missing_match_input']==1
    # Same declared split with an omitted row must fail rather than silently drop.
    def incomplete(corpus,path,split):
        v,m,_=data(int(expected[split][0]));yield [v],[m]
    monkeypatch.setattr(runner,'verified_prefix_batches',incomplete)
    bad=tmp_path/'bad';bad.mkdir()
    with pytest.raises(ValueError,match='Incomplete unique'):runner.execute(args,bad,{})
