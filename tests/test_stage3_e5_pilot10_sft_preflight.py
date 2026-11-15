"""E5 pilot10 reader/CPU preflight: synthetic sources, real Arrow and tokenizer."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage234_pilot10 import POLICY, SPLITS
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
import htp_reproduction.stage3_e5_pilot10_cost as cost
import htp_reproduction.stage3_e5_pilot10_sft_data as data
import htp_reproduction.stage3_e5_pilot10_sft_preflight as run
from test_stage2_pilot10_sft import fixture as base_fixture
from test_stage2_sft_core import examples
from test_stage2_pilot10_encoding import models


def fixture(tmp_path,monkeypatch,n=65):
    c,old,v=base_fixture(tmp_path,monkeypatch,n)
    monkeypatch.setattr(cost,'ROOT',tmp_path)
    c.record.pop('variant');c.record.update(layout='road_only',rule=None,
        model_terminal={'synthetic':'model terminal'},encoding_terminal={'synthetic':'encoding terminal'})
    (c.path/'run.json').write_text(json.dumps(c.record));c.evidence.check(c.path/'run.json')
    p=tmp_path/'artifacts/terminal_pilot10';p.mkdir()
    v.pop('variant');v.update(kind='stage3_e5_pilot10_task_terminal_verification',experiment_id=p.name,
        **{k:c.record[k] for k in ['layout','rule','model_terminal','encoding_terminal']},
        stage2_winner_verified=False,actual_budget_matched=False,
        source_run_sha256=sha256(c.path/'run.json'),verified_artifact_sha256=c.evidence.hashes.copy())
    (p/'run.json').write_text(json.dumps(v));monkeypatch.setattr(data,'verify_code',lambda *a:None)
    return c,p,v


def test_canonical_arrow_reader_mask_lengths_bounds_and_cache(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch,131);d=data.VerifiedE5Pilot10TaskDataset(c,'train',p,cache_shards=1)
    for i in [130,0,63,64,65,129]:
        assert d[i]==examples()[i%3] and d.trip_id(i)==i*3 and len(d.cache)==1
    x=d[0];x['input_ids'][0]=999;assert d[0]['input_ids'][0]==1
    for i in [-1,131,True,.5]:
        with pytest.raises(IndexError):d[i]
    for s in ['test','unknown']:
        with pytest.raises(ValueError):data.VerifiedE5Pilot10TaskDataset(c,s,p)
    ledger=data.training_token_accounting(d,'given_route')
    assert ledger['per_epoch_supervised_tokens']==sum(sum(t!=-100 for t in d[i]['labels']) for i in range(len(d)))
    assert ledger['two_epoch_supervised_tokens']==2*ledger['per_epoch_supervised_tokens']
    assert ledger['actual_budget_matched'] is False
    d.split='validation'
    with pytest.raises(ValueError,match='TRAIN'):data.training_token_accounting(d,'given_route')


@pytest.mark.parametrize('field',['kind','status','city','layout','task','counts','population_policy','data_fraction',
    'test_dispatch_allowed','full_dispatch_allowed','stage2_winner_verified','actual_budget_matched','model_provenance',
    'source_run_sha256','experiment_id','rule','model_terminal','encoding_terminal','missing_val','extra_test','rows','boundary','stats','hashes'])
def test_wrong_or_partial_terminal_cannot_authorize_reader(tmp_path,monkeypatch,field):
    c,p,v=fixture(tmp_path,monkeypatch)
    if field=='missing_val':v['splits'].pop('validation')
    elif field=='extra_test':v['splits']['test']=deepcopy(v['splits']['validation'])
    elif field=='rows':v['splits']['train']['rows']-=1
    elif field=='boundary':v['splits']['validation']['all_answer_boundaries_verified']=False
    elif field=='stats':v['splits']['train']['token_lengths']={}
    elif field=='hashes':v['verified_artifact_sha256']={}
    else:v[field]='wrong'
    (p/'run.json').write_text(json.dumps(v))
    with pytest.raises(ValueError):data.VerifiedE5Pilot10TaskDataset(c,'train',p)


def test_live_terminal_and_modified_arrow_rejected(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch)
    with monkeypatch.context() as m:
        def alive(path):raise RuntimeError('Source producer is still alive')
        m.setattr(data,'no_live_output',alive)
        with pytest.raises(RuntimeError,match='alive'):data.VerifiedE5Pilot10TaskDataset(c,'train',p)
    d=data.VerifiedE5Pilot10TaskDataset(c,'train',p);shard=Path(d.shards[-1]['path']);shard.write_bytes(shard.read_bytes()+b'bad')
    with pytest.raises(ValueError,match='fingerprint'):d[64]


def test_only_bound_selected_train_cost_can_be_compared(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch);d=data.VerifiedE5Pilot10TaskDataset(c,'train',p)
    path=tmp_path/'artifacts/cost';path.mkdir();(path/'run.json').write_text('{}')
    targets=np.tile(d.target_tokens[:,None],(1,len(cost.VARIANTS)))
    def arrays(ids,values,pin=True):
        np.savez(path/'train_layout_costs.npz',traj_ids=ids,target_tokens=values)
        if pin:
            for file in path.iterdir():c.evidence.check(file)
    arrays(d.canonical_ids,targets,pin=False)
    with pytest.raises(ValueError,match='absent'):data.require_selected_train_cost(c,d,path,'road_only')
    arrays(d.canonical_ids,targets)
    ok=data.require_selected_train_cost(c,d,path,'road_only');assert ok['all_target_token_counts_equal'] and not ok['actual_budget_matched']
    arrays(d.canonical_ids[::-1],targets)
    with pytest.raises(ValueError,match='IDs'):data.require_selected_train_cost(c,d,path,'road_only')
    targets[0,0]+=1;arrays(d.canonical_ids,targets)
    with pytest.raises(ValueError,match='lengths'):data.require_selected_train_cost(c,d,path,'road_only')
    with pytest.raises(ValueError,match='layout'):data.require_selected_train_cost(c,d,path,'fixed8_road')
    c.record['task']='destination';d.target_tokens[:]=2
    assert data.require_selected_train_cost(c,d,path,'road_only')['applicable'] is False
    d.target_tokens[0]=3
    with pytest.raises(ValueError,match='EOS'):data.require_selected_train_cost(c,d,path,'road_only')


def test_cpu_preflight_boundaries_and_complete_two_epoch_permutations(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch,131);d=data.VerifiedE5Pilot10TaskDataset(c,'train',p)
    monkeypatch.setattr(run,'authenticate',lambda a,r:(c,d,SimpleNamespace(pad_token_id=2),{},tmp_path))
    def forbidden(*a,**k):raise AssertionError('No CUDA, LLM forward or optimizer')
    monkeypatch.setattr(torch.cuda,'set_device',forbidden);monkeypatch.setattr(torch.nn.Module,'forward',forbidden)
    monkeypatch.setattr(torch.optim.AdamW,'step',forbidden)
    r=dict(base_model_files_sha256={},source_code_sha256={});run.preflight(SimpleNamespace(),r)
    assert r['status']=='completed' and r['gpu_hours']==0 and r['reader_shard_boundary_positions_checked']==6
    assert all(x['rows']==131 and x['updates']==3 and x['tail']==3 for x in r['complete_epoch_samplers'])
    assert r['complete_epoch_samplers'][0]['index_sha256']!=r['complete_epoch_samplers'][1]['index_sha256']
    assert all(x['samples']==64 for x in r['engineering_groups'])


@pytest.mark.parametrize('n,updates,tail',[(51653,1616,5),(51377,1606,49)])
def test_proposed_population_budget_is_only_an_index_simulation(n,updates,tail):
    assert run.update_budget(n)['total_updates']==updates
    for epoch in range(2):
        groups=list(full_epoch_update_indices(n,epoch=epoch));ids=[i for g in groups for i in g]
        assert sorted(ids)==list(range(n)) and len(groups[-1])==tail


def cli_args():
    a=['preflight','--city','porto','--layout','road_only','--task','given_route']
    for k in ['tokenizer','manifest','cost-run','cost-terminal','model-terminal','encoded','encoded-terminal','corpus','verification','output']:
        a+=['--'+k,'/fixture/'+k]
    return a


@pytest.mark.parametrize('fault',['valid','gpu','threads','mode','fixed8','labels'])
def test_cli_is_explicit_cpu_only_and_cannot_dispatch_training(monkeypatch,fault):
    import sys
    argv=cli_args();monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:monkeypatch.setenv(k,'1')
    if fault=='gpu':monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    if fault=='threads':monkeypatch.setenv('OMP_NUM_THREADS','2')
    if fault=='mode':argv+=['--mode','full']
    if fault=='fixed8':argv[argv.index('road_only')]='fixed8_road'
    if fault=='labels':argv+=['--labels','/fixture/labels']
    monkeypatch.setattr(sys,'argv',argv)
    if fault=='valid':assert run.arguments().layout=='road_only'
    else:
        with pytest.raises(SystemExit):run.arguments()


@pytest.mark.parametrize('task',['given_route','destination'])
@pytest.mark.parametrize('layout',run.LAYOUTS)
def test_real_e5_rq_task_writer_independent_terminal_then_sft_reader(tmp_path,models,monkeypatch,task,layout):
    from test_stage3_e5_pilot10_task_corpus import build
    import htp_reproduction.verify_stage3_e5_pilot10_task_corpus as terminal
    from htp_reproduction.stage3_e5_pilot10_task_source import E5Pilot10TaskCorpus
    a,r,fresh,proof=build(tmp_path,models,monkeypatch,task,layout)
    p=tmp_path/'artifacts/verified_task_pilot10';p.mkdir()
    result=dict(kind='stage3_e5_pilot10_task_terminal_verification',experiment_id=p.name,status='passed',city=a.city,
        layout=a.layout,task=a.task,seed=42,population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        corpus=str(a.corpus),full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        stage2_winner_verified=False,actual_budget_matched=False)
    terminal.verify(a,result);(p/'run.json').write_text(json.dumps(result));monkeypatch.setattr(data,'verify_code',lambda *a:None)
    certs={k:r[k] for k in ['rule','model_terminal','encoding_terminal']}
    c=E5Pilot10TaskCorpus(a.corpus,fresh(),task=a.task,layout=a.layout,expected_model_provenance=proof,
        expected_certificates=certs,encoded=a.encoded,tokenizer=a.tokenizer,model=a.model,matching=a.matching,labels=a.labels)
    for split in SPLITS:
        d=data.VerifiedE5Pilot10TaskDataset(c,split,p,cache_shards=1);rows=list(c.chunks(split))[0]
        assert d.canonical_ids.tolist()==c.source['ids'][split].tolist()
        for i,row in enumerate(rows):assert d[i]['labels']==[-100]*row['prefix_tokens']+row['input_ids'][row['prefix_tokens']:]
        if split=='train':
            ledger=data.training_token_accounting(d,task)
            assert ledger['per_epoch_supervised_tokens']==sum(x['target_tokens'] for x in rows)
            if task=='destination':assert ledger['per_epoch_supervised_tokens']==2*len(rows)


def test_source_closure_contains_both_independent_modules_and_all_certifiers():
    assert run.SOURCES==run.code_paths(run.__file__)
    for n in ['stage3_e5_pilot10_sft_preflight','stage3_e5_pilot10_sft_data','verify_stage3_e5_pilot10_task_corpus',
        'stage3_e5_pilot10_task_source','stage3_e5_pilot10_model_source']:
        assert 'src/htp_reproduction/'+n+'.py' in run.SOURCES
    assert all((ROOT/p).is_file() for p in run.SOURCES)


@pytest.mark.parametrize('failure',[False,True])
def test_run_locked_exclusive_output_and_failed_evidence_preservation(tmp_path,monkeypatch,failure):
    monkeypatch.setattr(cost,'ROOT',tmp_path)
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run,'SOURCES',[])
    monkeypatch.setattr(run,'revision',lambda:'synthetic-git')
    monkeypatch.setattr(run,'source_evidence',lambda r:None)
    monkeypatch.setattr(run,'verify_code',lambda *a:None)
    a=SimpleNamespace(city='porto',layout='road_only',task='given_route',
        **{k:tmp_path/('artifacts/'+k+'_pilot10') for k in ['output','corpus','verification','tokenizer','manifest']})
    def worker(args,record):
        (args.output/'partial.txt').write_text('retained')
        if failure:raise ValueError('injected preflight failure')
        record['status']='completed'
    monkeypatch.setattr(run,'preflight',worker)
    if failure:
        with pytest.raises(ValueError,match='injected'):run.run_locked(a)
    else:run.run_locked(a)
    saved=(a.output/'run.json').read_bytes();r=json.loads(saved)
    assert r['status']==('failed' if failure else 'completed') and r['finished_utc']
    assert r['training_dispatch_allowed'] is False and r['sft_release_allowed'] is False
    with pytest.raises(FileExistsError):run.run_locked(a)
    assert (a.output/'run.json').read_bytes()==saved and (a.output/'partial.txt').read_text()=='retained'
