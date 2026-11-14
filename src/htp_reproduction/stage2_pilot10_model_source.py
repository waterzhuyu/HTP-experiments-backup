"""Authenticate a completed, independently trained 10% E3 tokenizer on CPU.

All variants, including E3-a, require their own pilot checkpoint. This module
does not launch training, resume a checkpoint, or release a scientific gate.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess

import torch

from .common import ROOT, UPSTREAM, sha256
from .h1_sources import CITY_COUNTS
from .stage234_pilot10 import POLICY, PilotNativeDataset, load_manifest
from .stage2_pilot10_train import MicrobatchPolicy, construct_model
from .stage2_model_source import strict_fp32_state
from .stage2_segments import road_blocks
from .stage3_e5_model_source import (validate_epoch_metadata, validate_rng,
    validate_optimizer_and_schedule)


INITIALIZATION = 'Original RQVAE constructor seed42; original Node2Vec road embeddings; no RQ warm start'


def training_code_paths():
    names = ['stage2_pilot10_train', 'stage2_encoder', 'stage2_rqvae', 'stage234_pilot10',
             'h1_sources', 'common', 'gpu_guard', 'stage2_gpu_check', 'stage2_native_data',
             'stage2_segments', 'stage2_vector_check']
    return ([ROOT/f'src/htp_reproduction/{name}.py' for name in names]
            + [ROOT/'uv.lock'] + [UPSTREAM/name for name in
               ('utils.py', 'model/rqvae.py', 'model/rq_quant.py', 'model/unet.py')])


def owned(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT/'artifacts'):
        raise ValueError('Only trusted local workspace artifacts allowed')
    return path


def validate_record(record, *, city, variant):
    if city not in CITY_COUNTS or variant not in {'E3-a', 'E3-b', 'E3-c'}:
        raise ValueError('Explicit pilot city and E3 variant required')
    rows = CITY_COUNTS[city]['train']//10
    steps = 100*math.ceil(rows/2048)
    required = dict(kind='stage2_pilot10_tokenizer_training', status='completed',
        experiment_scope='pilot10', population_policy=POLICY, city=city, variant=variant,
        seed=42, epochs=100, completed_epochs=100, training_dataset_rows=rows,
        pilot_train_population_verified=rows, logical_rank_batch=512,
        logical_ranks_per_update=4, effective_batch=2048,
        optimizer_steps=steps, expected_optimizer_steps=steps, data_fraction=.1,
        test_dispatch_allowed=False, full_dispatch_allowed=False, formal_hypothesis_result=False,
        precision='BF16 autocast, FP32 parameters', initialization=INITIALIZATION)
    if any(type(record.get(k)) is not type(v) or record[k] != v for k,v in required.items()):
        raise ValueError('Own completed 100epoch seed42 pilot10 tokenizer required')
    if 'full_train_population_verified' in record:
        raise ValueError('Full-trained source cannot be relabeled as pilot10')
    capacity = record.get('capacity_preflight', {})
    if (record.get('microbatch_policy') != asdict(MicrobatchPolicy())
            or capacity.get('rows') != rows or capacity.get('all_trips_fit_individually') is not True):
        raise ValueError('Exact pilot capacity and microbatch policy required')
    for key, size in [('git_revision', 40), ('checkpoint_sha256', 64),
                      ('population_manifest_sha256', 64), ('road_embedding_sha256', 64),
                      ('initial_encoder_sha256', 64), ('initial_codebook_sha256', 64)]:
        value = record.get(key)
        if not isinstance(value, str) or len(value) != size or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Missing producer fingerprint: '+key)
    for key in ('encoder_max_update', 'first_codebook_max_update'):
        if type(record.get(key)) not in (int, float) or not math.isfinite(record[key]) or record[key] <= 0:
            raise ValueError('Finite positive trained weight update required')


def verify_training_code(record, evidence):
    paths = training_code_paths()
    if set(record['source_code_sha256']) != {str(p.relative_to(ROOT)) for p in paths}:
        raise ValueError('Complete pilot training source inventory required')
    for path in paths:
        name = str(path.relative_to(ROOT)); digest = record['source_code_sha256'][name]
        evidence.check(path, digest)
        content = subprocess.check_output(['git', 'show', record['git_revision']+':'+name], cwd=ROOT)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError('Source bytes differ from recorded producer Git: '+name)


def quantized_population(dataset, variant):
    total = 0
    for row in dataset:
        record = row['record']
        if variant == 'E3-a':
            total += (len(record['gps_seq'])+7)//8
        else:
            total += sum(b.count > 0 for b in road_blocks(record['path'], row['occurrence'],
                record['time_seq'], variant=variant))
    if total <= 0:
        raise ValueError('Nonempty selected TRAIN quantized population required')
    return total


def validate_payload(payload, state, record):
    if (payload.get('next_epoch') != 100 or payload.get('optimizer_steps') != record['optimizer_steps']
            or payload.get('source_code_sha256') != record['source_code_sha256']
            or payload.get('data_source_sha256') != record['data_source_sha256']):
        raise ValueError('Final checkpoint budget/source differs')
    other = payload.get('model')
    if not isinstance(other, dict) or set(other) != set(state):
        raise ValueError('Final export parameter set differs from epoch100')
    for key, value in state.items():
        saved = other[key]
        if (not isinstance(value, torch.Tensor) or not isinstance(saved, torch.Tensor)
                or value.dtype != saved.dtype or value.shape != saved.shape
                or not torch.equal(value, saved)):
            raise ValueError('Final export differs from epoch100: '+key)
    validate_rng(payload)


def load_terminal_pilot10(tokenizer_path, *, city, variant, manifest_path):
    """Return frozen CPU FP32 model, selected-population source, and evidence."""
    root, manifest = owned(tokenizer_path), owned(manifest_path)
    fast = json.loads((root/'run.json').read_text())
    # Reject running/full/foreign runs before data or tensor deserialization.
    validate_record(fast, city=city, variant=variant)
    if (Path(fast['output']).resolve() != root or fast['experiment_id'] != root.name
            or Path(fast['population_manifest']).resolve() != manifest):
        raise ValueError('Explicit run and population paths differ')
    if sha256(manifest/'run.json') != fast['population_manifest_sha256']:
        raise ValueError('Expected pilot population fingerprint differs')
    population, arrays, hashes = load_manifest(manifest, city)
    dataset = PilotNativeDataset(city, manifest, 'train')
    source = dataset.source; evidence = source['evidence']
    if (dataset.record != population or len(dataset) != fast['training_dataset_rows']
            or fast['resolved_model_config'] != source['cfg']
            or fast['train_normalization'] != population['normalization']
            or source['prepared']['normalization'] != population['normalization']):
        raise ValueError('Own selected TRAIN/config/normalization differ')
    if evidence.hashes != fast['data_source_sha256']:
        raise ValueError('Producer selected data source inventory differs')
    for name, digest in hashes.items():
        # Evidence records canonical paths; population manifests retain symlink spellings.
        if fast['data_source_sha256'].get(str(Path(name).resolve())) != digest:
            raise ValueError('Pilot selection missing from training provenance')
    for name, digest in fast['data_source_sha256'].items(): evidence.check(name, digest)
    record = evidence.record(root/'run.json')
    if record != fast: raise ValueError('Training record changed during authentication')
    verify_training_code(record, evidence)
    evidence.check(root/'epochs.jsonl')
    epochs = [json.loads(line) for line in (root/'epochs.jsonl').read_text().splitlines()]
    complete = []
    for i in range(1, 101):
        directory = root/'checkpoints'/f'epoch_{i:03d}'
        item = evidence.record(directory/'complete.json')
        evidence.check(directory/'training.pt', item['checkpoint_sha256'])
        complete.append(item)
    validate_epoch_metadata(epochs, complete, train_rows=len(dataset))
    expected_hits = quantized_population(dataset, variant)
    if any(sum(layer) != expected_hits for check in complete for layer in check['codebook_hits']):
        raise ValueError('Epoch RQ hit population differs from selected TRAIN supports')
    if (record['last_epoch'] != epochs[-1]
            or Path(record['latest_checkpoint']).resolve() != root/'checkpoints/epoch_100'):
        raise ValueError('Final checkpoint does not follow epoch100')
    evidence.check(root/'model.pt', record['checkpoint_sha256'])
    state = torch.load(root/'model.pt', map_location='cpu', weights_only=True)
    payload = torch.load(root/'checkpoints/epoch_100/training.pt', map_location='cpu', weights_only=False)
    validate_payload(payload, state, record)
    road_file = source['data']/'road_emb_128d.pt'
    digest = evidence.check(road_file, source['prepared']['source_sha256']['road_emb_128d.pt'])
    if digest != record['road_embedding_sha256']:
        raise ValueError('Static Node2Vec initialization changed')
    roads = torch.load(road_file, map_location='cpu', weights_only=True)
    if (not isinstance(roads, torch.Tensor) or roads.dtype != torch.float32
            or roads.shape != (source['cfg']['num_roads'], 128) or not torch.isfinite(roads).all()):
        raise ValueError('Original finite FP32 road embeddings required')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base, model = construct_model(source['cfg'], roads, variant)
    from utils import get_optimizer
    expected_optimizer = get_optimizer(model.parameters(), source['cfg']['optimizer'])
    expected_metadata = dict(type=type(expected_optimizer).__name__,
        defaults=json.loads(json.dumps(expected_optimizer.defaults)),
        schedule=source['cfg']['optimizer'], gradient_clipping=None)
    if record.get('optimizer') != expected_metadata:
        raise ValueError('Recorded optimizer configuration differs')
    del expected_optimizer
    initial = (base.encoder.conv_in.weight.detach().clone(),
               base.rq_quant.codebooks[0].codebook.weight.detach().clone())
    for value, key in zip(initial, ('initial_encoder_sha256', 'initial_codebook_sha256'), strict=True):
        if hashlib.sha256(value.numpy().tobytes()).hexdigest() != record[key]:
            raise ValueError('Independent seed42 constructor diagnostic differs')
    if (sum(p.numel() for p in base.parameters()) != record['model_parameters']
            or len(base.state_dict()) != record['model_state_tensors']):
        raise ValueError('Model architecture differs')
    strict_fp32_state(base, state)
    for old, new, key in zip(initial, (base.encoder.conv_in.weight, base.rq_quant.codebooks[0].codebook.weight),
                            ('encoder_max_update', 'first_codebook_max_update'), strict=True):
        if not math.isclose(float((new.detach()-old).abs().max()), record[key], rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError('Trained weight update diagnostic differs')
    optimizer_check = validate_optimizer_and_schedule(payload, model, source['cfg'], epochs,
                                                     steps=record['optimizer_steps'])
    model.eval().requires_grad_(False)
    evidence.recheck()
    # The downstream population has exactly two pilot splits. Parent full-model
    # metadata remains historical data provenance, never the returned model.
    selected_source = dict(city=city, data=source['data'], cfg=source['cfg'], prepared=source['prepared'],
        evidence=evidence, counts={s:len(a['traj_ids']) for s,a in arrays.items()},
        indices={s:a['raw_rows'] for s,a in arrays.items()}, ids={s:a['traj_ids'] for s,a in arrays.items()},
        population=population, population_manifest=manifest, parent_counts=source['counts'],
        parent_corpus=source['corpus'], normalization_fit_scope='selected TRAIN only')
    provenance = dict(kind='authenticated_pilot10_tokenizer', city=city, variant=variant,
        training_run=str(root), git_revision=record['git_revision'], checkpoint_sha256=record['checkpoint_sha256'],
        population_manifest=str(manifest), population_manifest_sha256=record['population_manifest_sha256'],
        policy=POLICY, counts=selected_source['counts'], epochs_verified=100, optimizer_steps=record['optimizer_steps'],
        quantized_supports_per_epoch=expected_hits, final_state_equals_epoch100=True,
        optimizer_check=optimizer_check, verified_files=len(evidence.hashes), device='cpu', precision='float32',
        full_dispatch_allowed=False, test_dispatch_allowed=False, formal_hypothesis_result=False,
        limitation='100 epoch producer metadata/checkpoint SHA and final tensors/optimizer/RNG checked; no independent training replay, GPU RNG replay, resume execution or quality result. Native-cache hashes are rechecked from the current cache manifest, which the producer did not separately pin in run.json; this does not establish historical cache immutability. Parent full RQ is only hashed as inherited data provenance, never loaded as pilot weights.')
    return model, selected_source, provenance
