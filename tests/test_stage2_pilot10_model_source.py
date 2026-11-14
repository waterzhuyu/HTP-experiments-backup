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
from htp_reproduction.stage2_pilot10_model_source import (INITIALIZATION, validate_record,
    validate_payload, load_terminal_pilot10, quantized_population, verify_training_code)
from test_stage234_pilot10 import fixture_rows
from utils import get_optimizer, get_scheduler


def terminal_record(city='chengdu', variant='E3-c', rows=51653):
    steps=100*math.ceil(rows/2048)
    return dict(kind='stage2_pilot10_tokenizer_training', status='completed',
        experiment_scope='pilot10', population_policy=POLICY, city=city, variant=variant,
        seed=42, epochs=100, completed_epochs=100, training_dataset_rows=rows,
        pilot_train_population_verified=rows, logical_rank_batch=512,
        logical_ranks_per_update=4, effective_batch=2048, optimizer_steps=steps,
        expected_optimizer_steps=steps, data_fraction=.1, full_dispatch_allowed=False,
        test_dispatch_allowed=False, formal_hypothesis_result=False,
        precision='BF16 autocast, FP32 parameters', initialization=INITIALIZATION,
        microbatch_policy=asdict(MicrobatchPolicy()), capacity_preflight=dict(rows=rows,all_trips_fit_individually=True),
        git_revision='a'*40, checkpoint_sha256='b'*64, population_manifest_sha256='c'*64,
        road_embedding_sha256='d'*64, initial_encoder_sha256='e'*64, initial_codebook_sha256='f'*64,
        encoder_max_update=.1, first_codebook_max_update=.1)


@pytest.mark.parametrize('city,rows',[('chengdu',51653),('porto',51377)])
@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_exact_real_city_budgets_and_all_variants(city,rows,variant):
    validate_record(terminal_record(city,variant,rows),city=city,variant=variant)


@pytest.mark.parametrize('key,value',[
    ('status','running'),('status','failed'),('kind','stage2_full_tokenizer_training'),
    ('training_dataset_rows',516534),('pilot_train_population_verified',51654),
    ('data_fraction',1.),('population_policy','foreign'),('experiment_scope','full'),
    ('full_dispatch_allowed',True),('test_dispatch_allowed',True),
    ('completed_epochs',99),('optimizer_steps',2599),('seed',43),('epochs',100.),
    ('variant','E3-a'),('city','porto'),('git_revision',''),('population_manifest_sha256','bad'),
    ('encoder_max_update',0),('first_codebook_max_update',float('nan')),
    ('formal_hypothesis_result',True),('initialization','Reused full model'),
])
def test_wrong_or_partial_source_cannot_pass(key,value):
    record=terminal_record();record[key]=value
    with pytest.raises(ValueError):validate_record(record,city='chengdu',variant='E3-c')


def test_full_claim_cannot_be_silently_relabelled():
    record=terminal_record();record['full_train_population_verified']=516534
    with pytest.raises(ValueError):validate_record(record,city='chengdu',variant='E3-c')


def test_reject_running_before_dataset_or_model_loading(tmp_path,monkeypatch):
    import htp_reproduction.stage2_pilot10_model_source as module
    monkeypatch.setattr(module,'ROOT',tmp_path)
    run=tmp_path/'artifacts/running';run.mkdir(parents=True)
    record=terminal_record();record['status']='running'
    (run/'run.json').write_text(json.dumps(record))
    monkeypatch.setattr(module,'PilotNativeDataset',lambda *a:pytest.fail('Must not load dataset'))
    with pytest.raises(ValueError):load_terminal_pilot10(run,city='chengdu',variant='E3-c',manifest_path=run)
    with pytest.raises(ValueError,match='trusted local'):
        load_terminal_pilot10(tmp_path/'external',city='chengdu',variant='E3-c',manifest_path=run)


def test_source_bytes_must_match_exact_producer_git(tmp_path,monkeypatch):
    import htp_reproduction.stage2_pilot10_model_source as module
    worker=tmp_path/'worker.py';worker.write_bytes(b'original code')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'training_code_paths',lambda:[worker])
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**k:b'original code')
    record={'source_code_sha256':{'worker.py':sha256(worker)},'git_revision':'a'*40}
    verify_training_code(record,Evidence())
    worker.write_bytes(b'edited code');record['source_code_sha256']['worker.py']=sha256(worker)
    with pytest.raises(ValueError,match='producer Git'):verify_training_code(record,Evidence())


def rng_payload():
    return dict(torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        shuffle_rng=torch.Generator().manual_seed(42).get_state(),cuda_rng=torch.zeros(24,dtype=torch.uint8))


@pytest.mark.parametrize('defect',['weight','dtype','epoch','steps','source','rng'])
def test_final_payload_corruption_rejected(defect):
    record=dict(optimizer_steps=2600,source_code_sha256={'a':'b'},data_source_sha256={'c':'d'})
    state={'w':torch.ones(2)}
    payload=dict(next_epoch=100,model=deepcopy(state),**record,**rng_payload())
    validate_payload(payload,state,record)
    if defect=='weight':payload['model']['w'][0]=2
    elif defect=='dtype':payload['model']['w']=payload['model']['w'].double()
    elif defect=='epoch':payload['next_epoch']=99
    elif defect=='steps':payload['optimizer_steps']=2599
    elif defect=='source':payload['data_source_sha256']={}
    else:payload['cuda_rng']=torch.ones(2)
    with pytest.raises(ValueError):validate_payload(payload,state,record)


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_full_loader_consumes_real_cpu_model_and_rejects_corruption(tmp_path,monkeypatch,variant):
    """Actual original-size CPU update, synthetic counts/100-manifest history.

    Population authentication is a fixture, earlier99 checkpoint files are
    checksum-only bytes, and CUDA RNG is synthetic. No production claim.
    """
    import htp_reproduction.stage2_pilot10_model_source as module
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
        torch.manual_seed(42);base,model=construct_model(cfg,roads,variant)
    initial=[base.encoder.conv_in.weight.detach().clone(),base.rq_quant.codebooks[0].codebook.weight.detach().clone()]
    bank=torch.tensor([[[.1,.2],[.2,.3]],[[.2,.3],[.4,.5]]]);lengths=torch.tensor([2,2])
    collator=TrainingCollator(variant,dict(min_lon=0,min_lat=0,max_lon=1,max_lat=1),z,bank,lengths,MicrobatchPolicy())
    batch=collator(rows)['microbatches'][0]['inputs']
    optimizer=get_optimizer(model.parameters(),cfg['optimizer']);scheduler=get_scheduler(optimizer,cfg['optimizer'])
    model.train();out=model(**batch)
    (out['recon_loss']+out['quant_loss']).backward();optimizer.step();optimizer.zero_grad();base.reset_codebook_hit()
    hit_count=quantized_population(rows,variant)
    epochs=[]
    for i in range(100):
        scheduler.step(i)
        epochs.append(dict(epoch=i+1,optimizer_steps=i+1,exact_unique_trips=3,microbatches=1,
            epoch_seconds=1.,loss=3.,recon_loss=2.,quant_loss=1.,lr=optimizer.param_groups[0]['lr']))
    state=deepcopy(base.state_dict());torch.save(state,run/'model.pt')
    record=terminal_record(variant=variant,rows=3)
    record.update(experiment_id=run.name,output=str(run),population_manifest=str(manifest),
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
    opt=optimizer.state_dict()
    # Synthetic declared100steps fixture, actual training above is one update.
    for slot in opt['state'].values():slot['step']=torch.tensor(100.)
    payload=dict(next_epoch=100,optimizer_steps=100,model=state,optimizer=opt,scheduler=scheduler.state_dict(),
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
        return out
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'CITY_COUNTS',{'chengdu':{'train':30,'validation':10,'test':10}})
    monkeypatch.setattr(module,'PilotNativeDataset',source_dataset)
    monkeypatch.setattr(module,'load_manifest',lambda *a:(population,arrays,manifest_hashes))
    monkeypatch.setattr(module,'training_code_paths',lambda:[worker])
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**k:b'fixture worker source')
    loaded,source,proof=load_terminal_pilot10(run,city='chengdu',variant=variant,manifest_path=manifest)
    loaded_base=loaded if variant=='E3-a' else loaded.backbone
    assert source['counts']==dict(train=3,validation=1) and 'test' not in source['ids']
    assert proof['quantized_supports_per_epoch']==hit_count and proof['final_state_equals_epoch100']
    assert not proof['full_dispatch_allowed'] and not proof['formal_hypothesis_result']
    assert all(not p.requires_grad and p.dtype==torch.float32 and p.device.type=='cpu' for p in loaded.parameters())
    for key,value in state.items():torch.testing.assert_close(value,loaded_base.state_dict()[key],rtol=0,atol=0)
    model.eval()
    with torch.no_grad():
        original=model(**batch);actual=loaded(**batch)
    codekey='code' if variant=='E3-a' else 'codes'
    torch.testing.assert_close(original[codekey],actual[codekey],rtol=0,atol=0)
    source['evidence'].recheck()
    # A different symlink target, missing canonical key, or digest mismatch is still rejected.
    saved_hash=manifest_hashes[str(alias)];manifest_hashes[str(alias)]='0'*64
    with pytest.raises(ValueError,match='Pilot selection missing'):
        load_terminal_pilot10(run,city='chengdu',variant=variant,manifest_path=manifest)
    manifest_hashes[str(alias)]=saved_hash
    foreign=data/'foreign';foreign.write_bytes(b'synthetic original raw data')
    alias.unlink();alias.symlink_to(foreign)
    with pytest.raises(ValueError,match='Pilot selection missing'):
        load_terminal_pilot10(run,city='chengdu',variant=variant,manifest_path=manifest)
    alias.unlink();alias.symlink_to(raw_target)
    altered=deepcopy(record);altered['population_manifest_sha256']='0'*64
    (run/'run.json').write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='population fingerprint'):
        load_terminal_pilot10(run,city='chengdu',variant=variant,manifest_path=manifest)
    (run/'run.json').write_text(json.dumps(record))
    # Hits cannot describe a different selected support population.
    path=run/'checkpoints/epoch_050/complete.json';old=path.read_text();item=json.loads(old)
    for hit in item['codebook_hits']:hit[0]+=1
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError,match='hit population'):
        load_terminal_pilot10(run,city='chengdu',variant=variant,manifest_path=manifest)
    path.write_text(old)
    (run/'checkpoints/epoch_099/training.pt').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='fingerprint'):
        load_terminal_pilot10(run,city='chengdu',variant=variant,manifest_path=manifest)
