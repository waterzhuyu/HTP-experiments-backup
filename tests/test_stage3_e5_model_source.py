from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import random

import numpy as np
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM, load_upstream, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage3_e5 import E5Rule
from htp_reproduction.stage3_e5_training import MicrobatchPolicy
from htp_reproduction.stage3_e5_model_source import (validate_terminal_record,
    validate_epoch_metadata, validate_final_payload, validate_rng,
    validate_optimizer_and_schedule, load_terminal_e5)
from htp_reproduction.stage2_model_source import strict_fp32_state
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE
from htp_reproduction.stage3_e5_io import encode_e5_native_batch
from test_stage2_native_data import fixture
from test_stage2_rqvae import model

load_upstream()
from utils import get_optimizer, get_scheduler


def record():
    return dict(kind='stage3_e5_full_tokenizer_training',status='completed',
        city='chengdu',architecture='E3-c',seed=42,epochs=100,completed_epochs=100,
        training_dataset_rows=516534,full_train_population_verified=516534,
        logical_rank_batch=512,logical_ranks_per_update=4,effective_batch=2048,
        optimizer_steps=25300,expected_optimizer_steps=25300,
        precision='BF16 autocast, FP32 parameters',
        initialization='Original RQVAE constructor seed42 and original Node2Vec; no warm start',
        rule=asdict(E5Rule()),git_revision='a'*40,
        checkpoint_sha256='a'*64,paired_protocol_sha256='b'*64,
        initial_encoder_sha256='c'*64,initial_codebook_sha256='d'*64,
        encoder_max_update=.2,first_codebook_max_update=.1,
        microbatch_policy=asdict(MicrobatchPolicy()),
        capacity_preflight={'rows':516534,'all_trips_fit_individually':True},
        source_code_sha256={'worker':'abc'},data_source_sha256={'train':'def'})


def epochs(rows=516534):
    result=[]
    for i in range(100):
        result.append(dict(epoch=i+1,optimizer_steps=(i+1)*math.ceil(rows/2048),
            exact_unique_trips=rows,loss=3.,recon_loss=2.,quant_loss=1.,
            epoch_seconds=2.,lr=1e-4,microbatches=math.ceil(rows/64)))
    complete=[dict(r,checkpoint_sha256='a'*64,
        codebook_hits=[[10]+[0]*(n-1) for n in [32,64,128,256]]) for r in result]
    return result,complete


def rng():
    # Synthetic CPU fixture: byte-format CUDA record, not a CUDA replay claim.
    return dict(torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),shuffle_rng=torch.Generator().manual_seed(42).get_state(),
        cuda_rng=torch.zeros(24,dtype=torch.uint8))


def test_complete_own_rule_and_road_only_require_explicit_match():
    r=record()
    validate_terminal_record(r,city='chengdu',expected_rule=E5Rule())
    with pytest.raises(ValueError,match='rule'):
        validate_terminal_record(r,city='chengdu',expected_rule=E5Rule(min_block_seconds=60))
    with pytest.raises(ValueError,match='rule'):
        validate_terminal_record(r,city='chengdu',expected_rule=None)
    r['rule']=None
    validate_terminal_record(r,city='chengdu',expected_rule=None)


@pytest.mark.parametrize('key,value',[
    ('status','running'),('status','failed'),('kind','stage2_full_tokenizer_training'),
    ('completed_epochs',99),('seed',43),('epochs',100.0),('architecture','E3-b'),
    ('training_dataset_rows',1024),('optimizer_steps',25299),
    ('effective_batch',64),('checkpoint_sha256','missing'),
    ('paired_protocol_sha256',None),('encoder_max_update',0),
    ('first_codebook_max_update',float('nan')),('git_revision',''),
])
def test_partial_foreign_engineering_or_unversioned_runs_rejected(key,value):
    r=record();r[key]=value
    with pytest.raises(ValueError):validate_terminal_record(r,city='chengdu',expected_rule=E5Rule())


@pytest.mark.parametrize('defect',['missing','coverage','step','loss','negative',
    'micro','manifest','hit_count','hit_shape','hit_fraction','hit_negative'])
def test_epoch_metadata_cannot_accept_incomplete_accounting(defect):
    e,c=epochs()
    validate_epoch_metadata(e,c,train_rows=516534)
    if defect=='missing':e.pop()
    elif defect=='coverage':e[9]['exact_unique_trips']-=1;c[9].update(e[9])
    elif defect=='step':e[9]['optimizer_steps']-=1;c[9].update(e[9])
    elif defect=='loss':e[9]['loss']+=1;c[9].update(e[9])
    elif defect=='negative':e[9]['epoch_seconds']=-1;c[9].update(e[9])
    elif defect=='micro':e[9]['microbatches']=1;c[9].update(e[9])
    elif defect=='manifest':c[9]['loss']=0
    elif defect=='hit_count':c[9]['codebook_hits'][1][0]=11
    elif defect=='hit_shape':c[9]['codebook_hits'][0].pop()
    elif defect=='hit_fraction':c[9]['codebook_hits'][0][0]=.5
    else:c[9]['codebook_hits'][0][0]=-1
    with pytest.raises(ValueError):validate_epoch_metadata(e,c,train_rows=516534)


def test_saved_rng_validation_preserves_all_caller_random_streams():
    r=rng()
    torch_state=torch.get_rng_state();python_state=random.getstate();numpy_state=np.random.get_state()
    validate_rng(r)
    assert torch.equal(torch.get_rng_state(),torch_state)
    assert random.getstate()==python_state
    np.testing.assert_array_equal(np.random.get_state()[1],numpy_state[1])
    r['python_rng']=('corrupt',)
    with pytest.raises((ValueError,TypeError)):validate_rng(r)
    assert torch.equal(torch.get_rng_state(),torch_state)
    assert random.getstate()==python_state


@pytest.mark.parametrize('defect',['step','epoch','rule','data','code','weight','dtype','rng'])
def test_final_export_checkpoint_contract_detects_mismatch(defect):
    r=record();state={'w':torch.tensor([1.,2.])}
    payload=dict(next_epoch=100,optimizer_steps=25300,rule=r['rule'],
        source_code_sha256=r['source_code_sha256'],data_source_sha256=r['data_source_sha256'],
        model=deepcopy(state),optimizer={'x':1},scheduler={'y':2},**rng())
    validate_final_payload(payload,state,r)
    if defect=='step':payload['optimizer_steps']-=1
    elif defect=='epoch':payload['next_epoch']=99
    elif defect=='rule':payload['rule']=None
    elif defect=='data':payload['data_source_sha256']={}
    elif defect=='code':payload['source_code_sha256']={}
    elif defect=='weight':payload['model']['w'][0]+=1
    elif defect=='dtype':payload['model']['w']=payload['model']['w'].double()
    else:payload['cuda_rng']=torch.tensor([1.])
    with pytest.raises(ValueError):validate_final_payload(payload,state,r)


def optimizer_fixture():
    cfg=yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text())
    tiny=torch.nn.Linear(2,1)
    optimizer=get_optimizer(tiny.parameters(),cfg['optimizer'])
    scheduler=get_scheduler(optimizer,cfg['optimizer'])
    # One actual update; fixture validates mechanics, not 100 training epochs.
    tiny(torch.tensor([[.2,.4]])).square().sum().backward()
    optimizer.step();optimizer.zero_grad()
    e=[]
    for i in range(100):
        scheduler.step(i);e.append({'lr':optimizer.param_groups[0]['lr']})
    return tiny,cfg,e,dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict())


@pytest.mark.parametrize('defect',[None,'lr','moment','moment_shape','step','group','scheduler'])
def test_actual_optimizer_state_and_original_schedule_validation(defect):
    m,cfg,e,p=optimizer_fixture()
    slot=next(iter(p['optimizer']['state'].values()))
    if defect=='lr':e[9]['lr']*=2
    elif defect=='moment':slot['exp_avg'][0]=float('nan')
    elif defect=='moment_shape':slot['exp_avg']=torch.zeros(98)
    elif defect=='step':slot['step']+=1
    elif defect=='group':p['optimizer']['param_groups'][0]['eps']=.4
    elif defect=='scheduler':p['scheduler']['t_initial']=77
    if defect is None:
        out=validate_optimizer_and_schedule(p,m,cfg,e,steps=1)
        assert out['saved_parameter_slots']==2 and out['epoch_lr_schedule_verified']==100
    else:
        with pytest.raises(ValueError):validate_optimizer_and_schedule(p,m,cfg,e,steps=1)


def test_real_backbone_checkpoint_reload_reproduces_e5_codes_exactly(model,tmp_path):
    rows,mbr,z,geo,geo_n=fixture()
    from htp_reproduction.stage3_e5 import collate_e5_native
    rows[0]['record']['gps_seq'][6:9]=rows[0]['record']['gps_seq'][5]
    rule=E5Rule(min_block_seconds=0)
    b=collate_e5_native(rows,rule=rule,mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    model(**b['model_inputs'])['loss'].backward();optimizer.step()
    model.backbone.reset_codebook_hit()
    path=tmp_path/'model.pt';torch.save(model.backbone.state_dict(),path)
    evidence=Evidence();evidence.check(path,sha256(path))
    state=torch.load(path,map_location='cpu',weights_only=True)
    loaded=Stage2BlockRQVAE(strict_fp32_state(deepcopy(model.backbone),state)).eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    kwargs=dict(rule=rule,mbr=mbr,num_roads=3,view='full_native')
    assert encode_e5_native_batch(model,rows,**kwargs)==encode_e5_native_batch(loaded,rows,**kwargs)
    assert all(not p.requires_grad and p.dtype==torch.float32 for p in loaded.parameters())
    evidence.recheck()
    path.write_bytes(path.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='fingerprint'):evidence.recheck()


def test_loader_rejects_outside_workspace_before_deserialization(tmp_path):
    with pytest.raises(ValueError,match='trusted local'):
        load_terminal_e5('/missing',tmp_path,expected_rule=E5Rule(),paired_protocol_path='/missing')

def test_loader_full_artifact_chain_and_changed_protocol_checkpoint(tmp_path,monkeypatch):
    """Synthetic 100-manifest fixture plus real one-update model, not a run."""
    import htp_reproduction.stage3_e5_model_source as module
    from model.rqvae import RQVAE
    from htp_reproduction.stage3_e5 import collate_e5_native
    cfg=yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text())
    cfg['num_roads']=3
    run=tmp_path/'artifacts/runs/e5_fixture'
    data=tmp_path/'artifacts/data'
    corpus=tmp_path/'artifacts/corpus'
    native=tmp_path/'artifacts/stage2_native/chengdu_20261114_attempt1'
    for p in [run,data,corpus,native]:p.mkdir(parents=True)
    worker=tmp_path/'worker.py';worker.write_text('# synthetic dependency fixture')
    protocol=tmp_path/'paired.md';protocol.write_text('Synthetic test, no research release.')
    train=data/'processed_train_traj.pkl';train.write_bytes(b'synthetic no GPS')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123);roads=torch.randn(3,128)
        torch.manual_seed(42);base=RQVAE(cfg,roads)
    torch.save(roads,data/'road_emb_128d.pt')
    initial=(base.encoder.conv_in.weight.detach().clone(),
             base.rq_quant.codebooks[0].codebook.weight.detach().clone())
    model=Stage2BlockRQVAE(base).train()
    optimizer=get_optimizer(model.parameters(),cfg['optimizer'])
    scheduler=get_scheduler(optimizer,cfg['optimizer'])
    rows,mbr,z,geo,geo_n=fixture()
    batch=collate_e5_native(rows,rule=E5Rule(),mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    model(**batch['model_inputs'])['loss'].backward();optimizer.step();optimizer.zero_grad()
    e,c=epochs()
    for i,item in enumerate(e):
        scheduler.step(i);item['lr']=optimizer.param_groups[0]['lr'];c[i].update(item)
    base.reset_codebook_hit()
    state=base.state_dict();torch.save(state,run/'model.pt')
    code_hash={'worker.py':sha256(worker)}
    original_hashes={str(p):sha256(p) for p in [train,data/'road_emb_128d.pt']}
    output={}
    for name in ['offsets.npy','earliest_occurrence.npy','latest_occurrence.npy','ambiguous.npy','route_sha256.npy']:
        path=native/name;path.write_bytes(name.encode());output[name]=sha256(path)
    counts=dict(train=516534,validation=26058,test=60288)
    cache=dict(kind='stage2_full_native_alignment_cache',status='completed',
        city='chengdu',counts=counts,rows_written=sum(counts.values()),corpus=str(corpus),
        source_sha256=original_hashes,output_sha256=output)
    (native/'run.json').write_text(json.dumps(cache))
    hashes={**original_hashes,**{str(native/k):v for k,v in output.items()},
            **{str(p):sha256(p) for p in [native/'run.json',protocol,worker]}}
    r=record()
    r.update(output=str(run),paired_protocol=str(protocol),paired_protocol_sha256=sha256(protocol),
        checkpoint_sha256=sha256(run/'model.pt'),resolved_model_config=cfg,train_normalization=z,
        source_code_sha256=code_hash,data_source_sha256=hashes,gpu=0,
        model_parameters=sum(p.numel() for p in base.parameters()),
        initial_encoder_sha256=hashlib.sha256(initial[0].numpy().tobytes()).hexdigest(),
        initial_codebook_sha256=hashlib.sha256(initial[1].numpy().tobytes()).hexdigest(),
        encoder_max_update=float((base.encoder.conv_in.weight.detach()-initial[0]).abs().max()),
        first_codebook_max_update=float((base.rq_quant.codebooks[0].codebook.weight.detach()-initial[1]).abs().max()),
        last_epoch=e[-1],latest_checkpoint=str(run/'checkpoints/epoch_100'))
    r['invocation']=dict(function='htp_reproduction.stage3_e5_training.fit_full_e5',
        city='chengdu',rule=r['rule'],gpu=0,output=str(run),paired_protocol_path=str(protocol))
    opt=optimizer.state_dict()
    # Declared budget is synthetic fixture metadata, not claimed training.
    for slot in opt['state'].values():slot['step']=torch.tensor(25300.)
    payload=dict(next_epoch=100,optimizer_steps=25300,rule=r['rule'],
        source_code_sha256=code_hash,data_source_sha256=hashes,model=state,
        optimizer=opt,scheduler=scheduler.state_dict(),**rng())
    for i in range(1,101):
        directory=run/'checkpoints'/f'epoch_{i:03d}';directory.mkdir(parents=True)
        if i==100:torch.save(payload,directory/'training.pt')
        else:(directory/'training.pt').write_bytes(f'Checksum-only fixture epoch {i}'.encode())
        c[i-1]['checkpoint_sha256']=sha256(directory/'training.pt')
        (directory/'complete.json').write_text(json.dumps(c[i-1]))
    (run/'epochs.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in e))
    (run/'run.json').write_text(json.dumps(r))
    source=dict(city='chengdu',counts=counts,corpus=corpus,cfg=cfg,data=data,
        prepared=dict(normalization=z,output_sha256={train.name:sha256(train)},
            source_sha256={'road_emb_128d.pt':sha256(data/'road_emb_128d.pt')}))
    def fake_original_source(_):
        evidence=Evidence()
        for name,h in original_hashes.items():evidence.check(name,h)
        return dict(source,evidence=evidence)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'_code_paths',lambda:[worker])
    monkeypatch.setattr(module,'verified_rq_source',fake_original_source)
    loaded,checked,rule,proof=load_terminal_e5(corpus,run,expected_rule=E5Rule(),paired_protocol_path=protocol)
    assert rule==E5Rule() and proof['epochs_verified']==100
    assert proof['final_state_equals_epoch100'] and not proof['stage2_winner_verified']
    assert all(not p.requires_grad and p.device.type=='cpu' for p in loaded.parameters())
    for key,v in state.items():torch.testing.assert_close(v,loaded.backbone.state_dict()[key],rtol=0,atol=0)
    checked['evidence'].recheck()
    protocol.write_text('changed protocol')
    with pytest.raises(ValueError,match='fingerprint'):
        load_terminal_e5(corpus,run,expected_rule=E5Rule(),paired_protocol_path=protocol)
    protocol.write_text('Synthetic test, no research release.')
    (run/'checkpoints/epoch_099/training.pt').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='fingerprint'):
        load_terminal_e5(corpus,run,expected_rule=E5Rule(),paired_protocol_path=protocol)


