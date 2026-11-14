"""Synthetic canonical10% data/auth fixtures + real tiny-Qwen CPU training."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage234_pilot10 import POLICY, SPLITS
from htp_reproduction.stage2_task_corpus import write_shard
from htp_reproduction.stage2_text import TaskCollator
from htp_reproduction.stage2_sft_core import adapter_state, make_optimizer, restore_checkpoint
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_sft_source import verify_step_stream
import htp_reproduction.stage2_pilot10_model_source as ms
import htp_reproduction.stage2_pilot10_sft_data as data
import htp_reproduction.stage2_pilot10_sft_run as run
from test_stage2_sft_core import tiny, examples


def fixture(tmp_path,monkeypatch,n=65):
    monkeypatch.setattr(ms,'ROOT',tmp_path)
    root=tmp_path/'artifacts'/'corpus';root.mkdir(parents=True);e=Evidence()
    r=dict(experiment_id='corpus',git_revision='a'*40,city='porto',variant='E3-c',task='given_route',
        model_provenance={'synthetic_model_auth':True},counts=dict(train=n,validation=3),selected_unique_coverage=n+3,
        context_capacity=1000,splits={})
    ids={}
    for j,s in enumerate(SPLITS):
        (root/s).mkdir();count=r['counts'][s];ids[s]=np.arange(count)*3+10000*j;shards=[]
        for start in range(0,count,64):
            rows=[]
            for trip in ids[s][start:start+64]:
                ex=examples()[int(trip//3)%3];prefix=ex['labels'].count(-100)
                rows.append(dict(traj_id=int(trip),prompt='synthetic',answer='synthetic',input_ids=ex['input_ids'],
                    prefix_tokens=prefix,target_tokens=len(ex['input_ids'])-prefix,match_status='full_native'))
            chunk=write_shard(root/s/f'chunk_{start//64:06d}.parquet',rows);shards.append(chunk);e.check(chunk['path'])
        r['splits'][s]=dict(shards=shards,status_counts={'full_native':count},token_lengths={'fixture_rows':count})
    (root/'run.json').write_text(json.dumps(r));e.check(root/'run.json')
    v=dict(kind='stage2_pilot10_task_terminal_verification',status='passed',seed=42,device='cpu',cpu_threads=1,
        population_policy=POLICY,data_fraction=.1,full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        corpus=str(root),source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],git_revision='a'*40,
        source_run_sha256=sha256(root/'run.json'),**{k:r[k] for k in ['city','variant','task','counts','model_provenance','selected_unique_coverage']},
        verified_artifact_sha256=e.hashes.copy(),source_code_sha256={n:sha256(ROOT/n) for n in data.TERMINAL_SOURCES},
        splits={s:dict(rows=r['counts'][s],selected_unique_coverage=True,all_text_and_tokens_rebuilt=True,
            all_answer_boundaries_verified=True,status_counts=r['splits'][s]['status_counts'],token_lengths=r['splits'][s]['token_lengths']) for s in SPLITS})
    path=tmp_path/'artifacts'/'terminal.json';path.write_text(json.dumps(v))
    # Only source Git bytes are fixture-replaced in this dataset test.
    monkeypatch.setattr(data,'verify_code',lambda r,e,s:None)
    return SimpleNamespace(path=root,evidence=e,record=r,source={'ids':ids}),path,v


def test_canonical_reader_lengths_mask_and_cache_are_exact(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch,n=131);d=data.VerifiedPilot10TaskDataset(c,'train',p,cache_shards=1)
    assert len(d)==131 and d.canonical_to_physical.tolist()==list(range(131))
    for i in [130,0,66,63,64,65,1,129]:assert d.trip_id(i)==i*3 and d[i]==examples()[i%3] and len(d.cache)==1
    row=d[0];row['input_ids'][0]=99;assert d[0]['input_ids'][0]==1
    for i in [-1,131,True,.5]:
        with pytest.raises(IndexError):d[i]
    for split in ['test','unknown']:
        with pytest.raises(ValueError):data.VerifiedPilot10TaskDataset(c,split,p)
    cost=data.training_token_accounting(d,'given_route')
    assert cost['two_epoch_supervised_tokens']==2*sum(sum(x!=-100 for x in d[i]['labels']) for i in range(len(d)))
    assert cost['actual_budget_matched'] is False
    with pytest.raises(ValueError):data.training_token_accounting(d,'destination')
    assert all(len(set(g))==64 for g in data.engineering_groups(d))


@pytest.mark.parametrize('fault',['kind','status','city','variant','task','counts','policy','fraction','test_allowed','model','source','missing_val','extra_test','rows','boundary','stats','hashes'])
def test_exact_terminal_and_two_split_population_required(tmp_path,monkeypatch,fault):
    c,p,v=fixture(tmp_path,monkeypatch)
    if fault=='kind':v['kind']='stage2_task_corpus_terminal_verification'
    elif fault=='status':v['status']='running'
    elif fault in ['city','variant','task']:v[fault]='wrong'
    elif fault=='counts':v['counts']=dict(train=513770,validation=24223)
    elif fault=='policy':v['population_policy']='full'
    elif fault=='fraction':v['data_fraction']=1.
    elif fault=='test_allowed':v['test_dispatch_allowed']=True
    elif fault=='model':v['model_provenance']={'wrong':True}
    elif fault=='source':v['source_run_sha256']='wrong'
    elif fault=='missing_val':v['splits'].pop('validation')
    elif fault=='extra_test':v['splits']['test']=deepcopy(v['splits']['validation'])
    elif fault=='rows':v['splits']['train']['rows']-=1
    elif fault=='boundary':v['splits']['validation']['all_answer_boundaries_verified']=False
    elif fault=='stats':v['splits']['train']['token_lengths']={'wrong':1}
    else:v['verified_artifact_sha256'].clear()
    p.write_text(json.dumps(v))
    with pytest.raises(ValueError):data.require_terminal_verification(c,p)


def test_post_verification_mutation_and_wrong_canonical_order_rejected(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch);d=data.VerifiedPilot10TaskDataset(c,'train',p)
    shard=Path(d.shards[-1]['path']);shard.write_bytes(shard.read_bytes()+b'bad')
    with pytest.raises(ValueError,match='fingerprint'):d[64]


@pytest.mark.parametrize('samples,steps,tail',[(51653,1616,5),(51377,1606,49)])
def test_actual_pilot_population_sampler_covers_each_trip_twice(samples,steps,tail):
    b=run.update_budget(samples);assert b['total_updates']==steps and b['final_update_samples']==tail
    orders=[]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(samples,epoch=epoch));order=[i for g in groups for i in g]
        assert len(groups)==steps//2 and len(groups[-1])==tail and sorted(order)==list(range(samples));orders.append(order)
    assert orders[0]!=orders[1]


def gate_records():
    current={k:{'fixture':k} for k in run.CONTRACT_KEYS}
    e=dict(**deepcopy(current),kind='stage2_pilot10_sft_engineering',status='completed',mode='engineering',
        optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,all_selected_training_completed=False,
        checkpoint_replay={'passed':True},real_gpu_loss_equivalence={'dense':1.,'answer_only':1.},
        new_parameter_max_updates={'x.trainable_tokens_delta':.01})
    return e,current


@pytest.mark.parametrize('key',run.CONTRACT_KEYS)
def test_engineering_requires_identical_pilot_controls(key):
    e,c=gate_records();run.check_engineering_record(e,c);e[key]='wrong'
    with pytest.raises(ValueError):run.check_engineering_record(e,c)


@pytest.mark.parametrize('key,value',[('kind','stage3_e5_sft_engineering'),('status','failed'),('mode','full'),
    ('optimizer_steps',1),('physical_optimizer_updates',2),('engineering_only',False),('all_selected_training_completed',True),
    ('checkpoint_replay',{'passed':False}),('real_gpu_loss_equivalence',{'dense':1.,'answer_only':2.}),
    ('real_gpu_loss_equivalence',{'dense':float('nan'),'answer_only':1.}),
    ('new_parameter_max_updates',{'x.trainable_tokens_delta':0.})])
def test_incomplete_or_foreign_engineering_does_not_release_training(key,value):
    e,c=gate_records();e[key]=value
    with pytest.raises(ValueError):run.check_engineering_record(e,c)


def test_cpu_preflight_checks_all_indices_without_llm_or_gpu(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch,n=131);d=data.VerifiedPilot10TaskDataset(c,'train',p)
    monkeypatch.setattr(run,'authenticate',lambda a,r:(c,d,SimpleNamespace(pad_token_id=2),{},tmp_path,{}))
    def forbidden(*a,**kw):raise AssertionError('No GPU/LLM in CPU preflight')
    monkeypatch.setattr(run,'build_model',forbidden);monkeypatch.setattr(run,'idle',forbidden)
    r=dict(base_model_files_sha256={},source_code_sha256={});run.preflight(SimpleNamespace(),r)
    assert r['status']=='completed' and r['gpu_hours']==0 and r['reader_shard_boundary_positions_checked']==6
    assert all(s['rows']==131 and s['updates']==3 and s['tail']==3 for s in r['complete_epoch_samplers'])


def test_worker_rechecks_busy_gpu_before_cuda(tmp_path,monkeypatch):
    checks=[]
    def idle(gpu):
        checks.append(gpu)
        if len(checks)==2:raise RuntimeError('GPU became busy')
        return [0,0]
    monkeypatch.setattr(run,'idle',idle)
    monkeypatch.setattr(run,'authenticate',lambda a,r:(None,None,None,None,None,None))
    def forbidden(*a,**kw):raise AssertionError('CUDA must not allocate on busy card')
    monkeypatch.setattr(run.torch.cuda,'set_device',forbidden);monkeypatch.setattr(run,'build_model',forbidden)
    with pytest.raises(RuntimeError,match='busy'):run.execute(SimpleNamespace(output=tmp_path,gpu=2),{})
    assert checks==[2,2]


def test_real_tiny_qwen_two_epochs_tail_checkpoint_and_token_ledger(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch);d=data.VerifiedPilot10TaskDataset(c,'train',p)
    output=tmp_path/'fit';output.mkdir();model=tiny(dropout=.05,checkpointing=True);before=adapter_state(model)
    budget=run.update_budget(len(d));optimizer,scheduler=make_optimizer(model,budget['total_updates'])
    contract={'fixture':'pilot10 canonical','seed':42};r={'budget':budget}
    run.fit_full(model,optimizer,scheduler,d,TaskCollator(2),'cpu',output,contract,r)
    events=[json.loads(x) for x in (output/'steps.jsonl').read_text().splitlines()]
    result=verify_step_stream(events,d.target_tokens,r['epochs'])
    assert result['verified_updates']==4 and result['full_sample_visits']==130
    assert [e['samples'] for e in events]==[64,1,64,1] and r['completed_epochs']==2 and r['all_selected_training_completed']
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(d),epoch=epoch));order=[i for g in groups for i in g]
        assert r['epochs'][epoch]['traj_id_order_sha256']==run.index_digest(d.canonical_ids[order])
        assert r['epochs'][epoch]['supervised_tokens']==int(d.target_tokens.sum())
        for e,g in zip(events[epoch*2:(epoch+1)*2],groups,strict=True):assert e['traj_ids_sha256']==run.index_digest(d.canonical_ids[g])
    final=adapter_state(model);assert any(not torch.equal(before[k],v) for k,v in final.items() if 'trainable_tokens_delta' in k)
    restored=tiny(dropout=.05,checkpointing=True);opt,sch=make_optimizer(restored,budget['total_updates'])
    progress=restore_checkpoint(output/'checkpoints/epoch_002',restored,opt,sch,contract=contract)
    assert progress==result['checkpoint_progress']['epoch_002']
    for k,v in adapter_state(restored).items():torch.testing.assert_close(v,final[k],rtol=0,atol=0)
    with pytest.raises(ValueError,match='budget'):run.fit_full(model,optimizer,scheduler,d,TaskCollator(2),'cpu',output,contract,{'budget':{}})


from test_stage2_pilot10_encoding import models


@pytest.mark.parametrize('task',['given_route','destination'])
def test_real_task_writer_terminal_to_pilot_sft_reader(tmp_path,models,monkeypatch,task):
    from test_stage2_pilot10_task_corpus import build
    import htp_reproduction.verify_stage2_pilot10_task_corpus as terminal
    from htp_reproduction.stage2_pilot10_task_source import Pilot10TaskCorpus
    a,r,fresh,proof=build(tmp_path,models,monkeypatch,task)
    result=dict(kind='stage2_pilot10_task_terminal_verification',status='passed',city=a.city,
        variant=a.variant,task=a.task,seed=42,population_policy=POLICY,data_fraction=.1,
        device='cpu',cpu_threads=1,corpus=str(a.corpus),full_dispatch_allowed=False,
        test_dispatch_allowed=False,formal_hypothesis_result=False)
    terminal.verify(a,result)
    a.output.write_text(json.dumps(result))
    monkeypatch.setattr(data,'verify_code',lambda *args:None)
    corpus=Pilot10TaskCorpus(a.corpus,fresh(),task=a.task,variant=a.variant,
        expected_model_provenance=proof,encoded=a.encoded,tokenizer=a.tokenizer,model=a.model,
        matching=a.matching,labels=a.labels)
    for split in ['train','validation']:
        ds=data.VerifiedPilot10TaskDataset(corpus,split,a.output,cache_shards=1)
        assert ds.canonical_ids.tolist()==corpus.source['ids'][split].tolist()
        rows=list(corpus.chunks(split))[0]
        for index,row in enumerate(rows):
            actual=ds[index]
            assert actual['input_ids']==row['input_ids']
            assert actual['labels']==[-100]*row['prefix_tokens']+row['input_ids'][row['prefix_tokens']:]
        ledger=data.training_token_accounting(ds,task)
        assert ledger['per_epoch_supervised_tokens']==sum(row['target_tokens'] for row in rows)
        if task=='destination':assert ledger['per_epoch_supervised_tokens']==2*len(ds)
