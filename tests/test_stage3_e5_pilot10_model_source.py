"""CPU synthetic checkpoint contracts, not a production 100epoch run."""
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

from htp_reproduction.common import UPSTREAM, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage234_pilot10 import POLICY, fit_normalization
from htp_reproduction.stage2_pilot10_train import construct_model, TrainingCollator, MicrobatchPolicy
from htp_reproduction.stage3_e5_pilot10_model_source import (INITIALIZATION, validate_record,
    validate_payload, load_terminal_e5_pilot10, quantized_population)
from htp_reproduction.stage3_e5_pilot10_training import KIND, CONFIG, LAYOUTS, rule_for
from htp_reproduction.stage3_e5_training import E5TrainingCollator
from test_stage234_pilot10 import fixture_rows
from utils import get_optimizer, get_scheduler


def terminal_record(city='chengdu', layout='road_only', rows=51653):
    steps=100*math.ceil(rows/2048)
    return dict(kind=KIND, status='completed',
        experiment_scope='pilot10', population_policy=POLICY, city=city, layout=layout, architecture='E3-c',
        actual_budget_matched=False,stage2_winner_verified=False,
        seed=42, epochs=100, completed_epochs=100, training_dataset_rows=rows,
        pilot_train_population_verified=rows, logical_rank_batch=512,
        logical_ranks_per_update=4, effective_batch=2048, optimizer_steps=steps,
        expected_optimizer_steps=steps, data_fraction=.1, full_dispatch_allowed=False,
        test_dispatch_allowed=False, formal_hypothesis_result=False,
        precision='BF16 autocast, FP32 parameters', initialization=INITIALIZATION,
        microbatch_policy=asdict(MicrobatchPolicy()), capacity_preflight=dict(rows=rows,all_trips_fit_individually=True),
        git_revision='a'*40, checkpoint_sha256='b'*64, population_manifest_sha256='c'*64,
        road_embedding_sha256='d'*64, initial_encoder_sha256='e'*64, initial_codebook_sha256='f'*64,
        encoder_max_update=.1, first_codebook_max_update=.1,
        cost_run_sha256='a'*64,cost_terminal_sha256='b'*64,protocol_sha256='c'*64)


@pytest.mark.parametrize('city,rows',[('chengdu',51653),('porto',51377)])
@pytest.mark.parametrize('layout',LAYOUTS)
def test_production_population_contract(city,rows,layout):
    validate_record(terminal_record(city,layout,rows),city=city,layout=layout)


@pytest.mark.parametrize('key,value',[
    ('kind','stage3_e5_full_tokenizer_training'),('status','running'),('data_fraction',1.),
    ('training_dataset_rows',516534),('completed_epochs',99),('optimizer_steps',2599),
    ('actual_budget_matched',True),('stage2_winner_verified',True),('full_dispatch_allowed',True),
    ('initialization','warmstart'),('seed',43),('layout','fixed8_road'),('cost_run_sha256',''),
    ('protocol_sha256','bad'),('epochs',100.),('first_codebook_max_update',0.),
])
def test_full_partial_foreign_or_gate_claim_rejected(key,value):
    r=terminal_record();r[key]=value
    with pytest.raises(ValueError):validate_record(r,city='chengdu',layout='road_only')


def test_full_claim_cannot_be_relabelled():
    r=terminal_record();r['full_train_population_verified']=516534
    with pytest.raises(ValueError):validate_record(r,city='chengdu',layout='road_only')


def rng_payload():
    return dict(torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        shuffle_rng=torch.Generator().manual_seed(42).get_state(),cuda_rng=torch.zeros(24,dtype=torch.uint8))


@pytest.mark.parametrize('layout',LAYOUTS)
def test_full_loader_consumes_real_cpu_model_and_rejects_corruption(tmp_path,monkeypatch,layout):
    """Actual original-size CPU update, synthetic counts/100-manifest history.

    Population authentication is a fixture, earlier99 checkpoint files are
    checksum-only bytes, and CUDA RNG is synthetic. No production claim.
    """
    import htp_reproduction.stage3_e5_pilot10_model_source as module
    torch.set_num_threads(1)
    run=tmp_path/'artifacts/runs/pilot_fixture';run.mkdir(parents=True)
    manifest=tmp_path/'artifacts/population';manifest.mkdir()
    data=tmp_path/'artifacts/data';data.mkdir()
    worker=tmp_path/'worker.py';worker.write_bytes(b'fixture worker source')
    rows=fixture_rows();z=fit_normalization([r['record'] for r in rows])
    population=dict(normalization=z,policy=POLICY)
    (manifest/'run.json').write_text(json.dumps(population))
    arrays={s:dict(raw_rows=np.arange(n),traj_ids=np.arange(n)+100) for s,n in [('train',3),('validation',1)]}
    hashes={str(manifest/'run.json'):sha256(manifest/'run.json')}
    raw_target=data/'raw_source';raw_target.write_bytes(b'synthetic original raw data')
    alias=data/'traj.parquet';alias.symlink_to(raw_target)
    hashes[str(raw_target)]=sha256(raw_target)
    manifest_hashes={str(alias) if k==str(raw_target) else k:v for k,v in hashes.items()}
    cfg=yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text());cfg['num_roads']=2
    torch.manual_seed(12);roads=torch.randn(2,128);torch.save(roads,data/'road_emb_128d.pt')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);base,model=construct_model(cfg,roads,'E3-c')
    initial=[base.encoder.conv_in.weight.detach().clone(),base.rq_quant.codebooks[0].codebook.weight.detach().clone()]
    bank=torch.tensor([[[.1,.2],[.2,.3]],[[.2,.3],[.4,.5]]]);lengths=torch.tensor([2,2])
    rule=rule_for(layout)
    collator=E5TrainingCollator(rule,dict(min_lon=0,min_lat=0,max_lon=1,max_lat=1),z,bank,lengths,MicrobatchPolicy(),view='full_native')
    batch=collator(rows)['microbatches'][0]['inputs']
    optimizer=get_optimizer(model.parameters(),cfg['optimizer']);scheduler=get_scheduler(optimizer,cfg['optimizer'])
    model.train();out=model(**batch)
    (out['recon_loss']+out['quant_loss']).backward();optimizer.step();optimizer.zero_grad();base.reset_codebook_hit()
    hit_count=quantized_population(rows,layout)
    epochs=[]
    for i in range(100):
        scheduler.step(i)
        epochs.append(dict(epoch=i+1,optimizer_steps=i+1,exact_unique_trips=3,microbatches=1,
            epoch_seconds=1.,loss=3.,recon_loss=2.,quant_loss=1.,lr=optimizer.param_groups[0]['lr']))
    state=deepcopy(base.state_dict());torch.save(state,run/'model.pt')
    record=terminal_record(layout=layout,rows=3)
    (tmp_path/'configs').mkdir();(tmp_path/CONFIG).write_text('{}')
    binding=dict(layout=layout,cost_run=str(data),cost_terminal=str(data),
        cost_run_sha256='a'*64,cost_terminal_sha256='b'*64,
        population_manifest=str(manifest),population_manifest_sha256=sha256(manifest/'run.json'),
        quantized_supports_per_epoch=hit_count,observed_points_per_epoch=sum(len(r['record']['gps_seq']) for r in rows))
    record.update(binding)
    record.update(rule=asdict(rule) if rule else None,gpu=0,protocol_path=str(tmp_path/CONFIG),protocol_sha256=sha256(tmp_path/CONFIG),
        invocation=dict(city='chengdu',layout=layout,manifest=str(manifest),cost_run=str(data),cost_terminal=str(data),gpu=0,output=str(run)),
        experiment_id=run.name,output=str(run),population_manifest=str(manifest),
        population_manifest_sha256=sha256(manifest/'run.json'),data_source_sha256=hashes.copy(),
        source_code_sha256={'worker.py':sha256(worker)},resolved_model_config=cfg,train_normalization=z,
        road_embedding_sha256=sha256(data/'road_emb_128d.pt'),checkpoint_sha256=sha256(run/'model.pt'),
        model_parameters=sum(p.numel() for p in base.parameters()),model_state_tensors=len(state),
        initial_encoder_sha256=hashlib.sha256(initial[0].numpy().tobytes()).hexdigest(),
        initial_codebook_sha256=hashlib.sha256(initial[1].numpy().tobytes()).hexdigest(),
        optimizer=dict(type=type(optimizer).__name__,defaults=json.loads(json.dumps(optimizer.defaults)),
            schedule=cfg['optimizer'],gradient_clipping=None),
        encoder_max_update=float((base.encoder.conv_in.weight.detach()-initial[0]).abs().max()),
        first_codebook_max_update=float((base.rq_quant.codebooks[0].codebook.weight.detach()-initial[1]).abs().max()),
        last_epoch=epochs[-1],latest_checkpoint=str(run/'checkpoints/epoch_100'))
    hashes[str(data/'road_emb_128d.pt')]=sha256(data/'road_emb_128d.pt')
    hashes[str(worker)]=sha256(worker)
    native=data/'native_manifest.json';native.write_text('{"cache":"fixture pinned"}')
    hashes[str(native)]=sha256(native)
    record['data_source_sha256']=hashes.copy()
    opt=optimizer.state_dict()
    # Synthetic declared100steps fixture, actual training above is one update.
    for slot in opt['state'].values():slot['step']=torch.tensor(100.)
    payload=dict(next_epoch=100,optimizer_steps=100,model=state,optimizer=opt,scheduler=scheduler.state_dict(),
        rule=record['rule'],pilot_binding={k:record[k] for k in ('layout','population_manifest_sha256','cost_run_sha256','cost_terminal_sha256','protocol_sha256')},
        source_code_sha256=record['source_code_sha256'],data_source_sha256=hashes.copy(),**rng_payload())
    for i,epoch in enumerate(epochs,1):
        path=run/'checkpoints'/f'epoch_{i:03d}';path.mkdir(parents=True)
        if i==100:torch.save(payload,path/'training.pt')
        else:(path/'training.pt').write_bytes(f'checksum-only fixture {i}'.encode())
        item=dict(epoch,checkpoint_sha256=sha256(path/'training.pt'),
            codebook_hits=[[hit_count]+[0]*(n-1) for n in [32,64,128,256]])
        (path/'complete.json').write_text(json.dumps(item))
    (run/'epochs.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in epochs))
    (run/'run.json').write_text(json.dumps(record))
    def source_dataset(*a):
        evidence=Evidence()
        for name,digest in hashes.items():evidence.check(name,digest)
        source=dict(evidence=evidence,cfg=cfg,prepared=dict(normalization=z,
            source_sha256={'road_emb_128d.pt':sha256(data/'road_emb_128d.pt')}),
            data=data,counts=dict(train=30,validation=10,test=10),corpus=data)
        class SyntheticDataset(list):pass
        out=SyntheticDataset(rows);out.source=source;out.record=population
        return out,rule,binding
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'CITY_COUNTS',{'chengdu':{'train':30,'validation':10,'test':10}})
    monkeypatch.setattr(module,'inputs',source_dataset)
    monkeypatch.setattr(module,'geometry_bank',lambda *a:None)
    monkeypatch.setattr(module,'load_manifest',lambda *a:(population,arrays,manifest_hashes))
    def verify_fixture(record,evidence):
        assert record['source_code_sha256']=={'worker.py':sha256(worker)}
        evidence.check(worker,record['source_code_sha256']['worker.py'])
    monkeypatch.setattr(module,'verify_code',verify_fixture)
    loaded,source,actual_rule,proof=load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    loaded_base=loaded.backbone
    assert actual_rule==rule and proof['native_cache_pinned_at_training']
    assert source['counts']==dict(train=3,validation=1) and 'test' not in source['ids']
    assert proof['quantized_supports_per_epoch']==hit_count and proof['final_state_equals_epoch100']
    assert not proof['full_dispatch_allowed'] and not proof['formal_hypothesis_result']
    assert all(not p.requires_grad and p.dtype==torch.float32 and p.device.type=='cpu' for p in loaded.parameters())
    for key,value in state.items():torch.testing.assert_close(value,loaded_base.state_dict()[key],rtol=0,atol=0)
    model.eval()
    with torch.no_grad():
        original=model(**batch);actual=loaded(**batch)
    codekey='codes'
    torch.testing.assert_close(original[codekey],actual[codekey],rtol=0,atol=0)
    source['evidence'].recheck()
    # A different symlink target, missing canonical key, or digest mismatch is still rejected.
    saved_hash=manifest_hashes[str(alias)];manifest_hashes[str(alias)]='0'*64
    with pytest.raises(ValueError,match='Pilot selection missing'):
        load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    manifest_hashes[str(alias)]=saved_hash
    foreign=data/'foreign';foreign.write_bytes(b'synthetic original raw data')
    alias.unlink();alias.symlink_to(foreign)
    with pytest.raises(ValueError,match='Pilot selection missing'):
        load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    alias.unlink();alias.symlink_to(raw_target)
    altered=deepcopy(record);altered['population_manifest_sha256']='0'*64
    (run/'run.json').write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='population fingerprint'):
        load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    (run/'run.json').write_text(json.dumps(record))
    for key,bad in [('cost_run_sha256','0'*64),('protocol_sha256','0'*64),('rule',{'foreign':True})]:
        altered=deepcopy(record);altered[key]=bad;(run/'run.json').write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    (run/'run.json').write_text(json.dumps(record))
    saved=native.read_bytes();native.write_bytes(b'changed historical cache')
    with pytest.raises(ValueError,match='fingerprint'):
        load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    native.write_bytes(saved)
    # Hits cannot describe a different selected support population.
    path=run/'checkpoints/epoch_050/complete.json';old=path.read_text();item=json.loads(old)
    for hit in item['codebook_hits']:hit[0]+=1
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError,match='hit population'):
        load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)
    path.write_text(old)
    (run/'checkpoints/epoch_099/training.pt').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='fingerprint'):
        load_terminal_e5_pilot10(run,city='chengdu',layout=layout,manifest_path=manifest,cost_run=data,cost_terminal=data)


@pytest.mark.parametrize('defect',['rule','binding','model','source','step','rng'])
def test_checkpoint_contract_rejects_cross_layout_or_cost_state(defect):
    r=dict(optimizer_steps=2600,rule={'min_block_seconds':15},source_code_sha256={'a':'b'},data_source_sha256={'c':'d'},
        layout='rule_gap15s',population_manifest_sha256='a'*64,cost_run_sha256='b'*64,
        cost_terminal_sha256='c'*64,protocol_sha256='d'*64)
    state={'weight':torch.ones(2)}
    p=dict(next_epoch=100,optimizer_steps=2600,rule=r['rule'],model=deepcopy(state),optimizer={'present':True},
        scheduler={'present':True},source_code_sha256=r['source_code_sha256'],data_source_sha256=r['data_source_sha256'],
        pilot_binding={k:r[k] for k in ('layout','population_manifest_sha256','cost_run_sha256','cost_terminal_sha256','protocol_sha256')},**rng_payload())
    validate_payload(p,state,r)
    if defect=='rule':p['rule']={'min_block_seconds':30}
    elif defect=='binding':p['pilot_binding']['cost_run_sha256']='e'*64
    elif defect=='model':p['model']['weight'][0]+=1
    elif defect=='source':p['data_source_sha256']={}
    elif defect=='step':p['optimizer_steps']=2599
    else:p['cuda_rng']=torch.ones(3)
    with pytest.raises(ValueError):validate_payload(p,state,r)
