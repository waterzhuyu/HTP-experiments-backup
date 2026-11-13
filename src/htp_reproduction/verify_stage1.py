"""Verify terminal RQ artifacts without claiming that resume execution was tested."""
import argparse
import json
import math
from pathlib import Path
import time
import traceback

import torch
from safetensors.torch import load_file

from .common import ROOT, dump_json, revision, sha256


def verify(run_path):
    source=Path(run_path).resolve();target=source/'checkpoint_check.json'
    if target.exists():raise FileExistsError('Verification already recorded; preserve its evidence')
    started=time.monotonic();r=dict(check_type='terminal_RQ_artifact_verification',status='running',
        run=str(source),analysis_revision=revision(),device='cpu',resume_execution_tested=False)
    try:
        training=json.loads((source/'run.json').read_text())
        if training['status']!='completed':raise ValueError('RQ training is not terminal-successful')
        epochs=training['resolved_config']['optimizer']['n_epochs']
        if training['completed_epochs']!=epochs:raise ValueError('Epoch budget incomplete')
        per_epoch=math.ceil(training['training_dataset_rows']/training['effective_batch'])
        expected_steps=per_epoch*epochs
        if training['optimizer_steps']!=expected_steps:raise ValueError('Optimizer budget incomplete')
        history=[json.loads(x) for x in (source/'epochs.jsonl').read_text().splitlines()]
        if [x['epoch'] for x in history]!=list(range(1,epochs+1)):raise ValueError('Missing/duplicated epoch history')
        if any(x['optimizer_steps']!=x['epoch']*per_epoch for x in history):raise ValueError('Epoch step count differs')
        for name,h in training['source_sha256'].items():
            path=Path(name) if Path(name).is_absolute() else ROOT/name
            if sha256(path)!=h:raise ValueError('Frozen implementation/data changed: '+name)
        checkpoint=source/'rqvae/rqvae.pt';checkpoint_hash=sha256(checkpoint)
        if checkpoint_hash!=training['checkpoint_sha256']:raise ValueError('Training checkpoint hash differs')
        recovery=Path(training['resume_checkpoint']);complete=json.loads((recovery/'complete.json').read_text())
        if complete['next_epoch']!=epochs or complete['global_step']!=expected_steps:
            raise ValueError('Recovery marker budget differs')
        if complete['source_sha256']!=training['source_sha256'] or complete['controls']!=training['resume_controls']:
            raise ValueError('Recovery controls differ')
        model=torch.load(checkpoint,map_location='cpu',weights_only=True)
        saved=load_file(str(recovery/'model.safetensors'),device='cpu')
        if model.keys()!=saved.keys():raise ValueError('Model/recovery state keys differ')
        matching=0;diagnostic=[]
        for key,value in model.items():
            if value.is_floating_point() and not torch.isfinite(value).all():raise ValueError('Nonfinite state: '+key)
            if key.endswith('codebook_hit'):
                diagnostic.append(key)
                if torch.count_nonzero(saved[key]):raise ValueError('Recovery hit counters were not reset')
            else:
                if not torch.equal(value,saved[key]):raise ValueError('Recovery model differs: '+key)
                matching+=1
        optimizer=torch.load(recovery/'optimizer.bin',map_location='cpu',weights_only=True)
        steps=[int(state['step']) for state in optimizer['state'].values() if 'step' in state]
        if not steps or any(step!=expected_steps for step in steps):raise ValueError('Saved optimizer steps differ')
        rng=[recovery/f'random_states_{rank}.pkl' for rank in range(training['world_size'])]
        required=rng+[recovery/'custom_checkpoint_0.pkl',recovery/'optimizer.bin',recovery/'model.safetensors']
        if any(not p.is_file() or p.stat().st_size==0 for p in required):raise ValueError('Recovery artifact missing/empty')
        r.update(status='passed',training_revision=training['git_revision'],completed_epochs=epochs,
            optimizer_steps=expected_steps,training_rows=training['training_dataset_rows'],
            checked_source_hashes=len(training['source_sha256']),checkpoint_sha256=checkpoint_hash,
            finite_state_tensors=len(model),exactly_matching_state_tensors=matching,
            reset_diagnostic_buffers=diagnostic,optimizer_parameter_states=len(steps),
            recovery_artifact_sha256={p.name:sha256(p) for p in required},
            scope='Checks budgets, frozen sources/data, finite tensors, exact saved weights, optimizer steps and recovery files. Does not execute a resumed optimizer update or measure generation quality.')
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(target,r)
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    print(json.dumps(verify(p.parse_args().run)))
