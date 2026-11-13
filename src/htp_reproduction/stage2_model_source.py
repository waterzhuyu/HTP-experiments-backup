"""Authenticate terminal E3 tokenizers; never infer completion from a checkpoint."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from .common import ROOT,load_upstream
from .h1_sources import verified_rq_source
from .h1_view_sources import _frozen_model
from .stage2_rqvae import Stage2BlockRQVAE


def validate_terminal_record(record,*,city,variant,train_rows):
    steps=100*math.ceil(train_rows/2048)
    required=dict(kind='stage2_full_tokenizer_training',status='completed',city=city,variant=variant,
        seed=42,epochs=100,completed_epochs=100,effective_batch=2048,logical_rank_batch=512,
        logical_ranks_per_update=4,training_dataset_rows=train_rows,
        full_train_population_verified=train_rows,optimizer_steps=steps,expected_optimizer_steps=steps)
    if variant not in {'E3-b','E3-c'} or any(record.get(k)!=v for k,v in required.items()):
        raise ValueError('Completed full-population 100epoch seed42 E3 tokenizer required')
    if (record.get('precision')!='BF16 autocast, FP32 parameters'
            or not record.get('checkpoint_sha256') or not record.get('git_revision')):
        raise ValueError('Terminal tokenizer provenance missing')


def validate_epochs(epochs,*,train_rows):
    per_epoch=math.ceil(train_rows/2048)
    if len(epochs)!=100:raise ValueError('All 100 epoch coverage records required')
    for i,row in enumerate(epochs,1):
        if (row.get('epoch')!=i or row.get('optimizer_steps')!=i*per_epoch
                or row.get('exact_unique_trips')!=train_rows
                or any(not isinstance(row.get(k),(int,float)) or not np.isfinite(row[k])
                    for k in ['loss','recon_loss','quant_loss','epoch_seconds','lr'])):
            raise ValueError('Epoch population, budget or finite metrics differ')


def strict_fp32_state(model,state):
    if (not isinstance(state,dict) or not state
            or any(not isinstance(v,torch.Tensor) or
                (v.is_floating_point() and (v.dtype!=torch.float32 or not torch.isfinite(v).all()))
                for v in state.values())):
        raise ValueError('Finite FP32 model state required')
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False)


def load_terminal_tokenizer(corpus_path,*,variant,tokenizer_path=None):
    """Return frozen CPU model + source evidence, allocating no CUDA context.

    E3-a authenticates the existing original complete model. E3-b/c authenticate
    their own completed run, all epoch metadata/checksums and the final state.
    The trusted final training checkpoint is loaded only after its SHA check.
    """
    if variant not in {'E3-a','E3-b','E3-c'}:raise ValueError('Unknown E3 variant')
    root=None;record=None
    if variant!='E3-a':
        if tokenizer_path is None:raise ValueError('Explicit completed new tokenizer path required')
        root=Path(tokenizer_path).resolve();record=json.loads((root/'run.json').read_text())
        # Fast rejection of running/failed/engineering artifacts, before large I/O.
        if record.get('status')!='completed' or record.get('kind')!='stage2_full_tokenizer_training':
            raise ValueError('Completed full-population 100epoch seed42 E3 tokenizer required')
    source=verified_rq_source(corpus_path);evidence=source['evidence']
    if variant=='E3-a':
        if tokenizer_path is not None and Path(tokenizer_path).resolve()!=source['rq']:
            raise ValueError('E3-a must use its authenticated original complete RQ run')
        model=_frozen_model(source,torch.device('cpu'))
        provenance=dict(variant=variant,training_run=str(source['rq']),
            git_revision=source['training']['git_revision'],checkpoint_sha256=source['cr']['checkpoint_sha256'],
            initialization='Reused authenticated original complete 100epoch RQ model')
    else:
        record=evidence.record(root/'run.json');train_rows=source['counts']['train']
        validate_terminal_record(record,city=source['city'],variant=variant,train_rows=train_rows)
        if (record['resolved_model_config']!=source['cfg']
                or record['train_normalization']!=source['prepared']['normalization']):
            raise ValueError('New tokenizer data/model configuration differs')
        for name,digest in list(evidence.hashes.items()):
            if name==str(root/'run.json'):continue
            if record['data_source_sha256'].get(name)!=digest:raise ValueError('Training source chain differs: '+name)
        for name,digest in record['data_source_sha256'].items():evidence.check(name,digest)
        for name,digest in record['source_code_sha256'].items():evidence.check(ROOT/name,digest)
        evidence.check(root/'epochs.jsonl')
        epochs=[json.loads(line) for line in (root/'epochs.jsonl').read_text().splitlines()]
        validate_epochs(epochs,train_rows=train_rows)
        for i,epoch in enumerate(epochs,1):
            checkpoint=root/'checkpoints'/f'epoch_{i:03d}'
            complete=evidence.record(checkpoint/'complete.json')
            if any(complete.get(k)!=v for k,v in epoch.items()):raise ValueError('Epoch completion manifest differs')
            evidence.check(checkpoint/'training.pt',complete['checkpoint_sha256'])
        if record['last_epoch']!=epochs[-1] or Path(record['latest_checkpoint']).resolve()!=root/'checkpoints/epoch_100':
            raise ValueError('Terminal checkpoint does not follow final epoch')
        path=root/'model.pt';evidence.check(path,record['checkpoint_sha256'])
        state=torch.load(path,map_location='cpu',weights_only=True)
        # This is our locally produced file, already authenticated above. Its
        # optimizer/RNG payload requires weights_only=False, never external input.
        terminal=torch.load(root/'checkpoints/epoch_100/training.pt',map_location='cpu',weights_only=False)
        if (terminal.get('next_epoch')!=100 or terminal.get('optimizer_steps')!=record['optimizer_steps']
                or terminal.get('source_code_sha256')!=record['source_code_sha256']
                or terminal.get('data_source_sha256')!=record['data_source_sha256']
                or set(terminal['model'])!=set(state)
                or any(not torch.equal(state[k],terminal['model'][k]) for k in state)):
            raise ValueError('Final exported model differs from completed epoch100 training state')
        del terminal
        roads_path=source['data']/'road_emb_128d.pt'
        evidence.check(roads_path,source['prepared']['source_sha256']['road_emb_128d.pt'])
        if evidence.hashes[str(roads_path.resolve())]!=record['road_embedding_sha256']:
            raise ValueError('Original road embedding initialization differs')
        roads=torch.load(roads_path,weights_only=True,map_location='cpu')
        if roads.shape!=(source['cfg']['num_roads'],128) or not torch.isfinite(roads).all():
            raise ValueError('Invalid original Node2Vec matrix')
        load_upstream()
        from model.rqvae import RQVAE
        with torch.random.fork_rng(devices=[]):base=RQVAE(source['cfg'],roads.float())
        model=Stage2BlockRQVAE(strict_fp32_state(base,state)).eval().requires_grad_(False)
        provenance=dict(variant=variant,training_run=str(root),git_revision=record['git_revision'],
            checkpoint_sha256=record['checkpoint_sha256'],epochs_verified=100,
            final_state_equals_epoch100=True,initialization=record['initialization'])
    evidence.recheck()
    return model,source,provenance
