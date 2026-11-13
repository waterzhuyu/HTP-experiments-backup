"""Terminal E5 model authentication for future encoding and evaluation.

Verifies full-training artifacts, not Stage2 winner selection, a fair-budget
protocol, or an E5 quality gate. Only trusted local workspace checkpoints are
deserialized. No CUDA allocation and no reconstruction/generation are needed.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from .common import ROOT, load_upstream
from .h1_sources import CITY_COUNTS, verified_rq_source, workspace_path
from .stage2_codec import SIZES
from .stage2_model_source import strict_fp32_state, validate_epochs
from .stage2_rqvae import Stage2BlockRQVAE
from .stage3_e5 import E5Rule
from .stage3_e5_training import _code_paths, MicrobatchPolicy


def rule_record(rule):
    if rule is not None and not isinstance(rule, E5Rule):
        raise ValueError('Explicit expected E5Rule or road-only None required')
    return None if rule is None else asdict(rule)


def validate_terminal_record(record, *, city, expected_rule):
    if city not in CITY_COUNTS:
        raise ValueError('Unknown complete frozen city')
    rows = CITY_COUNTS[city]['train']
    steps = 100 * math.ceil(rows / 2048)
    required = dict(kind='stage3_e5_full_tokenizer_training', status='completed',
        city=city, architecture='E3-c', seed=42, epochs=100, completed_epochs=100,
        training_dataset_rows=rows, full_train_population_verified=rows,
        logical_rank_batch=512, logical_ranks_per_update=4, effective_batch=2048,
        optimizer_steps=steps, expected_optimizer_steps=steps,
        precision='BF16 autocast, FP32 parameters',
        initialization='Original RQVAE constructor seed42 and original Node2Vec; no warm start')
    if any(record.get(k) != v for k,v in required.items()):
        raise ValueError('Complete own 100epoch full-TRAIN seed42 E5 run required')
    for k in ('seed','epochs','completed_epochs','training_dataset_rows',
              'full_train_population_verified','logical_rank_batch',
              'logical_ranks_per_update','effective_batch','optimizer_steps','expected_optimizer_steps'):
        if type(record[k]) is not int:
            raise ValueError('Integer full-training budget required')
    if 'rule' not in record or record['rule'] != rule_record(expected_rule):
        raise ValueError('Training rule differs from explicitly requested E5 working point')
    capacity=record.get('capacity_preflight',{})
    if (record.get('microbatch_policy')!=asdict(MicrobatchPolicy())
            or capacity.get('rows')!=rows or capacity.get('all_trips_fit_individually') is not True):
        raise ValueError('Complete TRAIN capacity and original microbatch policy required')
    for k in ('checkpoint_sha256','paired_protocol_sha256','initial_encoder_sha256','initial_codebook_sha256'):
        v = record.get(k)
        if not isinstance(v,str) or len(v)!=64 or any(x not in '0123456789abcdef' for x in v):
            raise ValueError('Missing terminal fingerprint: '+k)
    rev = record.get('git_revision','')
    if len(rev)!=40 or any(x not in '0123456789abcdef' for x in rev):
        raise ValueError('Missing producer revision')
    for k in ('encoder_max_update','first_codebook_max_update'):
        if type(record.get(k)) not in (float,int) or not math.isfinite(record[k]) or record[k] <= 0:
            raise ValueError('Finite positive actual training update required')


def validate_epoch_metadata(epochs, complete, *, train_rows):
    validate_epochs(epochs, train_rows=train_rows)
    if len(complete)!=100:
        raise ValueError('All epoch completion manifests required')
    for row, check in zip(epochs,complete,strict=True):
        if any(check.get(k)!=v for k,v in row.items()):
            raise ValueError('Checkpoint manifest differs from epoch log')
        if (type(row.get('microbatches')) is not int or row['microbatches'] < math.ceil(train_rows/64)
                or row['epoch_seconds'] <= 0 or row['lr'] < 0
                or any(row[k] < 0 for k in ('loss','recon_loss','quant_loss'))
                or not math.isclose(row['loss'],row['recon_loss']+row['quant_loss'],rel_tol=1e-6,abs_tol=1e-7)):
            raise ValueError('Invalid completed epoch loss/resource accounting')
        hits = check.get('codebook_hits')
        if not isinstance(hits,list) or len(hits)!=4:
            raise ValueError('Four epoch codebook hit arrays required')
        totals=[]
        for values,size in zip(hits,SIZES,strict=True):
            a=np.asarray(values)
            if (a.shape!=(size,) or a.dtype.kind not in 'iuf'
                    or not np.isfinite(a).all() or (a<0).any() or (a!=np.floor(a)).any()):
                raise ValueError('Invalid epoch codebook hits')
            totals.append(float(a.sum()))
        if min(totals)<=0 or len(set(totals))!=1:
            raise ValueError('RQ layers must account for the same nonempty block population')


def validate_rng(payload):
    """Validate CPU/Python/NumPy RNG formats without changing caller RNG."""
    cpu, python, numpy = torch.get_rng_state(), random.getstate(), np.random.get_state()
    try:
        torch.set_rng_state(payload['torch_rng'])
        random.setstate(payload['python_rng'])
        np.random.set_state(payload['numpy_rng'])
        torch.Generator(device='cpu').set_state(payload['shuffle_rng'])
        cuda=payload['cuda_rng']
        if not isinstance(cuda,torch.Tensor) or cuda.device.type!='cpu' or cuda.dtype!=torch.uint8 or cuda.ndim!=1 or not len(cuda):
            raise ValueError('Saved CUDA RNG must be a nonempty CPU byte vector')
    except (KeyError,TypeError,RuntimeError) as error:
        raise ValueError('Invalid saved RNG payload') from error
    finally:
        torch.set_rng_state(cpu);random.setstate(python);np.random.set_state(numpy)


def validate_final_payload(payload, state, record):
    if (payload.get('next_epoch') != 100 or payload.get('optimizer_steps') != record['optimizer_steps']
            or 'rule' not in payload or payload['rule'] != record['rule']
            or payload.get('source_code_sha256') != record['source_code_sha256']
            or payload.get('data_source_sha256') != record['data_source_sha256']):
        raise ValueError('Final epoch metadata/source/rule differs')
    other=payload.get('model')
    if not isinstance(other,dict) or set(other)!=set(state):
        raise ValueError('Final export parameter set differs from epoch100')
    for k,v in state.items():
        w=other[k]
        if (not isinstance(v,torch.Tensor) or not isinstance(w,torch.Tensor)
                or v.dtype!=w.dtype or v.shape!=w.shape or not torch.equal(v,w)):
            raise ValueError('Final export differs from epoch100: '+k)
    if not payload.get('optimizer') or not payload.get('scheduler'):
        raise ValueError('Final optimizer and scheduler required')
    validate_rng(payload)


def validate_optimizer_and_schedule(payload, model, cfg, epochs, *, steps):
    """Reconstruct exact optimizer ordering and original epoch LR schedule.

    Checks all saved moment slots; absent slots are reported, not fabricated.
    This is an inference-source check, not a claim of full resume execution.
    """
    load_upstream()
    from utils import get_optimizer, get_scheduler
    optimizer=get_optimizer(model.parameters(),cfg['optimizer'])
    scheduler=get_scheduler(optimizer,cfg['optimizer'])
    for i,epoch in enumerate(epochs):
        scheduler.step(i)
        if not math.isclose(epoch['lr'],optimizer.param_groups[0]['lr'],rel_tol=1e-12,abs_tol=1e-15):
            raise ValueError('Recorded epoch learning rate differs from original scheduler')
    expected=optimizer.state_dict()['param_groups']
    saved=payload['optimizer']
    if not isinstance(saved,dict) or set(saved)!={'state','param_groups'}:
        raise ValueError('Invalid optimizer state payload')
    if len(saved['param_groups'])!=len(expected):
        raise ValueError('Optimizer parameter grouping changed')
    for a,b in zip(expected,saved['param_groups'],strict=True):
        if a!=b:
            raise ValueError('Optimizer hyperparameters or parameter order differ')
    ordered=[p for g in optimizer.param_groups for p in g['params']]
    ids=[i for g in saved['param_groups'] for i in g['params']]
    if len(set(ids))!=len(ids) or not saved['state'] or not set(saved['state'])<=set(ids):
        raise ValueError('Optimizer moment IDs invalid')
    by_id=dict(zip(ids,ordered,strict=True))
    for key,slot in saved['state'].items():
        p=by_id[key]
        if set(slot)!={'step','exp_avg','exp_avg_sq'}:
            raise ValueError('Unexpected AdamW moment fields')
        n=slot['step']
        if not isinstance(n,torch.Tensor) or n.numel()!=1 or not torch.isfinite(n).all() or n.item()!=steps:
            raise ValueError('AdamW step budget differs')
        for name in ('exp_avg','exp_avg_sq'):
            x=slot[name]
            if (not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or x.shape!=p.shape
                    or not torch.isfinite(x).all() or (name=='exp_avg_sq' and (x<0).any())):
                raise ValueError('Invalid optimizer moment: '+name)
    # Timm scheduler has no optimizer reference in state_dict. Replayed config
    # and epoch stepping must produce the exact same serializable state.
    if payload['scheduler']!=scheduler.state_dict():
        raise ValueError('Final scheduler state differs from original 100epoch sequence')
    optimizer.load_state_dict(saved)
    return dict(saved_parameter_slots=len(saved['state']),parameter_tensors=len(ordered),
                absent_slots=len(ordered)-len(saved['state']),all_present_steps=steps,
                all_present_moments_finite=True,epoch_lr_schedule_verified=100)


def load_terminal_e5(corpus_path, tokenizer_path, *, expected_rule, paired_protocol_path):
    """Frozen CPU FP32 model, source, exact rule and provenance; no GPU context."""
    root=workspace_path(tokenizer_path)
    if not root.is_relative_to(ROOT/'artifacts'):
        raise ValueError('Only trusted local workspace artifact checkpoints allowed')
    fast=json.loads((root/'run.json').read_text())
    city=fast.get('city')
    validate_terminal_record(fast,city=city,expected_rule=expected_rule)
    source=verified_rq_source(corpus_path)
    if source['city']!=city:
        raise ValueError('Source corpus city differs from E5 run')
    evidence=source['evidence']
    original_hashes=evidence.hashes.copy()
    record=evidence.record(root/'run.json')
    validate_terminal_record(record,city=city,expected_rule=expected_rule)
    protocol=workspace_path(paired_protocol_path)
    if (workspace_path(record['output'])!=root or workspace_path(record['paired_protocol'])!=protocol
            or record['resolved_model_config']!=source['cfg']
            or record['train_normalization']!=source['prepared']['normalization']):
        raise ValueError('Run path/protocol/config/TRAIN normalization changed')
    evidence.check(protocol,record['paired_protocol_sha256'])
    if not protocol.read_text().strip():
        raise ValueError('Empty paired experiment protocol')
    inv=record.get('invocation',{})
    if inv!={'function':'htp_reproduction.stage3_e5_training.fit_full_e5',
             'city':city,'rule':rule_record(expected_rule),'gpu':record['gpu'],
             'output':str(root),'paired_protocol_path':str(protocol)}:
        raise ValueError('Recorded E5 invocation differs')
    for name,digest in original_hashes.items():
        if record['data_source_sha256'].get(name)!=digest:
            raise ValueError('Frozen source chain differs: '+name)
    required_code={str(p.relative_to(ROOT)) for p in _code_paths()}
    if set(record['source_code_sha256'])!=required_code:
        raise ValueError('Complete E5 training implementation fingerprints required')
    for name,digest in record['source_code_sha256'].items():
        evidence.check(ROOT/name,digest)
    for name,digest in record['data_source_sha256'].items():
        evidence.check(name,digest)
    native=ROOT/'artifacts/stage2_native'/f'{city}_20261114_attempt1'
    cached=evidence.record(native/'run.json')
    if (cached.get('kind')!='stage2_full_native_alignment_cache' or cached.get('status')!='completed'
            or cached.get('city')!=city or cached.get('counts')!=source['counts']
            or cached.get('rows_written')!=sum(source['counts'].values())
            or workspace_path(cached['corpus'])!=source['corpus']):
        raise ValueError('Full native alignment provenance differs')
    if set(cached['output_sha256'])!={'offsets.npy','earliest_occurrence.npy','latest_occurrence.npy','ambiguous.npy','route_sha256.npy'}:
        raise ValueError('All native alignment artifacts required')
    for name,digest in cached['output_sha256'].items():
        path=native/name
        evidence.check(path,digest)
        if record['data_source_sha256'].get(str(path.resolve()))!=digest:
            raise ValueError('Training used a different native layout')
    if str((native/'run.json').resolve()) not in record['data_source_sha256']:
        raise ValueError('Native manifest missing from training contract')
    for path,digest in [(source['data']/'processed_train_traj.pkl',source['prepared']['output_sha256']['processed_train_traj.pkl']),
                        (source['data']/'road_emb_128d.pt',source['prepared']['source_sha256']['road_emb_128d.pt'])]:
        evidence.check(path,digest)
        if record['data_source_sha256'].get(str(path.resolve()))!=digest:
            raise ValueError('TRAIN inputs missing from producer contract')
    for name,digest in cached['source_sha256'].items():
        evidence.check(name,digest)
    evidence.check(root/'epochs.jsonl')
    epochs=[json.loads(line) for line in (root/'epochs.jsonl').read_text().splitlines()]
    complete=[]
    for i in range(1,101):
        directory=root/'checkpoints'/f'epoch_{i:03d}'
        item=evidence.record(directory/'complete.json')
        evidence.check(directory/'training.pt',item['checkpoint_sha256'])
        complete.append(item)
    validate_epoch_metadata(epochs,complete,train_rows=source['counts']['train'])
    if (record['last_epoch']!=epochs[-1]
            or workspace_path(record['latest_checkpoint'])!=root/'checkpoints/epoch_100'):
        raise ValueError('Final checkpoint does not follow epoch100')
    path=root/'model.pt'
    evidence.check(path,record['checkpoint_sha256'])
    state=torch.load(path,map_location='cpu',weights_only=True)
    # Self-produced local checkpoint, full path/source/checksum authenticated.
    payload=torch.load(root/'checkpoints/epoch_100/training.pt',map_location='cpu',weights_only=False)
    validate_final_payload(payload,state,record)
    road_file=source['data']/'road_emb_128d.pt'
    roads=torch.load(road_file,map_location='cpu',weights_only=True)
    if (not isinstance(roads,torch.Tensor) or roads.dtype!=torch.float32
            or roads.shape!=(source['cfg']['num_roads'],128) or not torch.isfinite(roads).all()):
        raise ValueError('Original finite FP32 Node2Vec matrix required')
    load_upstream()
    from model.rqvae import RQVAE
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base=RQVAE(source['cfg'],roads)
    initial=(base.encoder.conv_in.weight.detach().clone(),
             base.rq_quant.codebooks[0].codebook.weight.detach().clone())
    for tensor,key in zip(initial,('initial_encoder_sha256','initial_codebook_sha256'),strict=True):
        if hashlib.sha256(tensor.numpy().tobytes()).hexdigest()!=record[key]:
            raise ValueError('Seed42 constructor diagnostic differs')
    if sum(p.numel() for p in base.parameters())!=record['model_parameters']:
        raise ValueError('Model architecture/parameter count differs')
    base=strict_fp32_state(base,state)
    model=Stage2BlockRQVAE(base).eval().requires_grad_(False)
    for old,new,key in zip(initial,(base.encoder.conv_in.weight,base.rq_quant.codebooks[0].codebook.weight),
                           ('encoder_max_update','first_codebook_max_update'),strict=True):
        if not math.isclose(float((new.detach()-old).abs().max()),record[key],rel_tol=1e-7,abs_tol=1e-9):
            raise ValueError('Final weight update diagnostic differs')
    optimizer_check=validate_optimizer_and_schedule(payload,model,source['cfg'],epochs,
                                                     steps=record['optimizer_steps'])
    del payload
    evidence.recheck()
    provenance=dict(kind='authenticated_complete_e5_tokenizer',city=city,
        training_run=str(root),git_revision=record['git_revision'],
        checkpoint_sha256=record['checkpoint_sha256'],rule=rule_record(expected_rule),
        paired_protocol=str(protocol),paired_protocol_sha256=record['paired_protocol_sha256'],
        epochs_verified=100,full_train_rows=source['counts']['train'],
        final_state_equals_epoch100=True,optimizer_check=optimizer_check,
        verified_files=len(evidence.hashes),device='cpu',precision='float32',
        formal_e5_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        limitation='Checks trusted run/source metadata,100 checkpoint SHA and final payload; does not independently replay 100 training epochs, establish research release, resume training or measure quality.')
    return model,source,expected_rule,provenance

