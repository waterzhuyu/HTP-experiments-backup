from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.h1_sources import Evidence, SPLITS
from htp_reproduction.stage2_sft_core import adapter_state, make_optimizer, restore_checkpoint
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_sft_source import verify_step_stream
from htp_reproduction.stage2_task_corpus import write_shard
from htp_reproduction.stage2_text import TaskCollator
from htp_reproduction.stage3_e5_sft_data import (VerifiedE5TaskDataset, compare_train_cost,
    engineering_groups, require_terminal_verification, require_train_cost, TERMINAL_SOURCES)
from htp_reproduction.stage3_e5_sft_run import CONTRACT_KEYS, check_engineering_record, fit_full, index_digest, update_budget
import htp_reproduction.stage3_e5_sft_run as runner
from test_stage2_sft_core import tiny, examples
from test_verify_stage3_e5_cost import fixture as cost_fixture


def fixture_source(tmp_path, *, reverse=True):
    """Synthetic dataset-layer fixture; not complete-model/production authentication."""
    root=tmp_path/'corpus';root.mkdir();e=Evidence();ids={};r=dict(experiment_id='fixture',git_revision='fixture-rev',
        city='porto',variant='E5',task='given_route',rule=None,model_provenance={'fixture':True},
        counts=dict(train=131,validation=3,test=5),full_unique_coverage=139,splits={})
    for j,split in enumerate(SPLITS):
        (root/split).mkdir();n=r['counts'][split];ids[split]=np.arange(n)*3+1000*j
        physical=ids[split][::-1] if reverse else ids[split]
        shards=[];status={'full_native':n};lengths={'fixture_count':n}
        for offset in range(0,n,64):
            rows=[]
            for t in physical[offset:offset+64]:
                sample=examples()[int(t//3)%3];prefix=sample['labels'].count(-100)
                rows.append(dict(traj_id=int(t),prompt='synthetic',answer='synthetic',input_ids=sample['input_ids'],
                    prefix_tokens=prefix,target_tokens=len(sample['input_ids'])-prefix,match_status='full_native'))
            shards.append(write_shard(root/split/f'chunk_{offset//64:06d}.parquet',rows));e.check(shards[-1]['path'])
        r['splits'][split]=dict(shards=shards,status_counts=status,token_lengths=lengths)
    (root/'run.json').write_text(json.dumps(r));e.check(root/'run.json')
    v=dict(kind='stage3_e5_task_corpus_terminal_verification',status='passed',seed=42,
        source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],source_run_sha256=sha256(root/'run.json'),
        **{k:r[k] for k in ['city','variant','task','rule','model_provenance','full_unique_coverage']},
        verified_artifact_sha256=e.hashes.copy(),source_code_sha256={n:sha256(ROOT/n) for n in TERMINAL_SOURCES},
        splits={s:dict(rows=r['counts'][s],full_unique_coverage=True,all_text_and_tokens_rebuilt=True,
            all_answer_boundaries_verified=True,status_counts=r['splits'][s]['status_counts'],
            token_lengths=r['splits'][s]['token_lengths']) for s in SPLITS})
    path=tmp_path/'verification.json';path.write_text(json.dumps(v))
    return SimpleNamespace(path=root,evidence=e,record=r,source={'ids':ids}),path,v


def test_canonical_id_mapping_has_exact_supervision_and_bounded_cache(tmp_path):
    corpus,path,_=fixture_source(tmp_path);d=VerifiedE5TaskDataset(corpus,'train',path,cache_shards=1)
    assert len(d)==131 and d.physical_ids.tolist()==d.canonical_ids[::-1].tolist()
    for i in [130,0,66,63,64,65,1,129]:
        assert d.trip_id(i)==i*3 and d[i]==examples()[i%3] and len(d.cache)==1
    changed=d[0];changed['input_ids'][0]=99;assert d[0]['input_ids'][0]==1
    for i in [-1,131,True,0.1]:
        with pytest.raises(IndexError):d[i]
    corpus.evidence.recheck()


def test_permutation_and_engineering_groups_do_not_depend_on_physical_order(tmp_path):
    (tmp_path/'a').mkdir();(tmp_path/'b').mkdir()
    a,ap,_=fixture_source(tmp_path/'a');b,bp,_=fixture_source(tmp_path/'b',reverse=False)
    da=VerifiedE5TaskDataset(a,'train',ap);db=VerifiedE5TaskDataset(b,'train',bp)
    assert engineering_groups(da)==engineering_groups(db)
    for group in engineering_groups(da):assert len(group)==len(set(group))==64
    assert engineering_groups(da)[0][:3]==[1,4,7]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(da),epoch=epoch));order=[i for g in groups for i in g]
        assert [len(g) for g in groups]==[64,64,3]
        assert np.array_equal(da.canonical_ids[order],db.canonical_ids[order])


@pytest.mark.parametrize('fault',['status','kind','rule','model','source','code','missing_split','rows','boundaries','stats','hashes'])
def test_terminal_requires_exact_e5_model_rule_and_all_splits(tmp_path,fault):
    c,p,v=fixture_source(tmp_path)
    if fault=='status':v['status']='running'
    elif fault=='kind':v['kind']='stage2_task_corpus_terminal_verification'
    elif fault=='rule':v['rule']={'gap':30}
    elif fault=='model':v['model_provenance']={'fixture':False}
    elif fault=='source':v['source_run_sha256']='wrong'
    elif fault=='code':v['source_code_sha256'].pop(next(iter(v['source_code_sha256'])))
    elif fault=='missing_split':v['splits'].pop('test')
    elif fault=='rows':v['splits']['validation']['rows']-=1
    elif fault=='boundaries':v['splits']['test']['all_answer_boundaries_verified']=False
    elif fault=='stats':v['splits']['train']['token_lengths']={'wrong':1}
    else:v['verified_artifact_sha256'].clear()
    p.write_text(json.dumps(v))
    with pytest.raises(ValueError):require_terminal_verification(c,p)


def test_post_verification_shard_mutation_is_rejected(tmp_path):
    c,p,_=fixture_source(tmp_path);d=VerifiedE5TaskDataset(c,'train',p)
    shard=Path(d.shards[-1]['path']);shard.write_bytes(shard.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='fingerprint'):d[0]


def test_same_rule_cost_joins_by_id_and_rejects_shifted_or_different_targets():
    _,arrays,ids=cost_fixture();targets=arrays['target_tokens'][np.argsort(arrays['traj_ids']),4]
    assert compare_train_cost(ids,targets,arrays,'rule_gap30s')['all_target_token_counts_equal']
    for bad_ids,bad_targets,rule in [(ids[::-1],targets,'rule_gap30s'),(ids,targets+1,'rule_gap30s'),
            (ids,targets,'road_only'),(ids,targets,'fixed8_road')]:
        with pytest.raises(ValueError):compare_train_cost(bad_ids,bad_targets,arrays,rule)


def test_cost_authentication_checks_saved_statistics_and_all_fingerprints(tmp_path):
    r,a,ids=cost_fixture();cost=tmp_path/'cost';cost.mkdir();config=tmp_path/'rules.json';config.write_text('{"rules":{}}')
    r.update(kind='stage3_e5_full_train_rule_cost_preparation',status='completed',seed=42,city='porto',
        experiment_id='synthetic-cost',git_revision='fixture-rev',rule_config={'rules':{}})
    for key in ['source_sha256','cache_sha256','tokenizer_sha256','source_code_sha256']:
        r[key]={str(config):sha256(config)}
    np.savez(cost/'train_layout_costs.npz',**a);r['output_sha256']={'train_layout_costs.npz':sha256(cost/'train_layout_costs.npz')}
    (cost/'run.json').write_text(json.dumps(r));terminal=tmp_path/'cost_check.json'
    v=dict(kind='stage3_e5_cost_terminal_verification',status='passed',city='porto',complete_unique_train_ids=3,
        all_source_output_code_sha_equal=True,all_saved_statistics_recomputed=True,source_run=str(cost),
        producer_run_sha256=sha256(cost/'run.json'),experiment_id='synthetic-cost',producer_git='fixture-rev',
        code_sha256=sha256(ROOT/'src/htp_reproduction/verify_stage3_e5_cost.py'))
    terminal.write_text(json.dumps(v));corpus=SimpleNamespace(evidence=Evidence(),record={'city':'porto'})
    class Data:
        canonical_ids=ids
        target_tokens=a['target_tokens'][np.argsort(a['traj_ids']),4]
        def __len__(self):return 3
    result=require_train_cost(corpus,Data(),terminal,rule_name='rule_gap30s',rules_config=config)
    assert result['rows']==3 and not result['actual_budget_matched']
    (cost/'train_layout_costs.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='fingerprint'):
        require_train_cost(corpus,Data(),terminal,rule_name='rule_gap30s',rules_config=config)


def engineering_records():
    current={k:dict(fixture=k) for k in CONTRACT_KEYS}
    e=dict(**deepcopy(current),kind='stage3_e5_sft_engineering',status='completed',mode='engineering',
        optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,full_training_completed=False,
        checkpoint_replay={'passed':True},real_gpu_loss_equivalence={'dense':1.,'answer_only':1.},
        new_parameter_max_updates={'x.trainable_tokens_delta':.01})
    return e,current


@pytest.mark.parametrize('key',CONTRACT_KEYS)
def test_full_sft_requires_exact_same_engineering_controls(key):
    eng,current=engineering_records();check_engineering_record(eng,current);eng[key]='changed'
    with pytest.raises(ValueError):check_engineering_record(eng,current)


@pytest.mark.parametrize('key,value',[('kind','stage2_task_sft_engineering'),('status','running'),('mode','full'),
    ('optimizer_steps',1),('physical_optimizer_updates',2),('engineering_only',False),('full_training_completed',True),
    ('checkpoint_replay',{'passed':False}),('real_gpu_loss_equivalence',{'dense':1.,'answer_only':2.}),
    ('real_gpu_loss_equivalence',{'dense':float('nan'),'answer_only':1.}),('new_parameter_max_updates',{}),
    ('new_parameter_max_updates',{'x.trainable_tokens_delta':0.}),('new_parameter_max_updates',{'x.trainable_tokens_delta':float('inf')})])
def test_failed_relabelled_or_incomplete_engineering_cannot_release_full(key,value):
    eng,current=engineering_records();eng[key]=value
    with pytest.raises(ValueError):check_engineering_record(eng,current)


def test_cpu_preflight_visits_mapped_shard_boundaries_and_full_samplers(tmp_path,monkeypatch):
    c,p,_=fixture_source(tmp_path);d=VerifiedE5TaskDataset(c,'train',p);r={'base_model_files_sha256':{},'source_code_sha256':{}}
    monkeypatch.setattr(runner,'authenticate',lambda a,record:(c,d,SimpleNamespace(pad_token_id=2),{},tmp_path,{}))
    def forbidden(*args,**kwargs):raise AssertionError('No GPU/model construction in CPU preflight')
    monkeypatch.setattr(runner,'build_model',forbidden);monkeypatch.setattr(runner,'idle',forbidden)
    runner.preflight(SimpleNamespace(),r)
    assert r['status']=='completed' and r['gpu_hours']==0 and r['reader_shard_boundary_positions_checked']==6
    assert len(r['complete_epoch_samplers'])==2
    assert all(s['rows']==131 and s['tail']==3 and s['updates']==3 for s in r['complete_epoch_samplers'])
    assert r['compact_cached_arrow_bytes']>0 and len(r['engineering_groups'])==2


def test_real_tiny_qwen_full_loop_retains_tail_and_checkpoint_contract(tmp_path):
    c,p,_=fixture_source(tmp_path);d=VerifiedE5TaskDataset(c,'train',p);output=tmp_path/'sft';output.mkdir()
    model=tiny(dropout=.05,checkpointing=True);initial=adapter_state(model);budget=update_budget(len(d))
    optimizer,scheduler=make_optimizer(model,budget['total_updates']);contract={'fixture':'E5 canonical IDs','seed':42}
    record={'budget':budget};fit_full(model,optimizer,scheduler,d,TaskCollator(2),'cpu',output,contract,record)
    events=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
    result=verify_step_stream(events,d.target_tokens,record['epochs'])
    assert result['verified_updates']==6 and result['full_sample_visits']==262
    assert [s['samples'] for s in events]==[64,64,3,64,64,3]
    assert record['full_training_completed'] and record['completed_epochs']==2
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(d),epoch=epoch));order=[i for g in groups for i in g]
        assert record['epochs'][epoch]['traj_id_order_sha256']==index_digest(d.canonical_ids[order])
        for event,indices in zip(events[epoch*3:(epoch+1)*3],groups,strict=True):
            assert event['traj_ids_sha256']==index_digest(d.canonical_ids[indices])
    final=adapter_state(model)
    assert any(not torch.equal(initial[k],final[k]) for k in final if 'trainable_tokens_delta' in k)
    restored=tiny(dropout=.05,checkpointing=True);opt,sch=make_optimizer(restored,budget['total_updates'])
    progress=restore_checkpoint(output/'checkpoints/epoch_002',restored,opt,sch,contract=contract)
    assert progress==result['checkpoint_progress']['epoch_002']
    for k,v in adapter_state(restored).items():torch.testing.assert_close(v,final[k],rtol=0,atol=0)
    with pytest.raises(ValueError,match='budget'):
        fit_full(model,optimizer,scheduler,d,TaskCollator(2),'cpu',output,contract,{'budget':{'total_updates':1}})
