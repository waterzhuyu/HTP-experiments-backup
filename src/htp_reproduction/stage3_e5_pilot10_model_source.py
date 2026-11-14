"""Authenticate an own100epoch E5 pilot10 model, cost binding and CPU final state.

Each frozen E5 layout requires its own independently initialized pilot checkpoint. This module
does not launch training, resume a checkpoint, or release a scientific gate.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import torch

from .common import ROOT, sha256
from .h1_sources import CITY_COUNTS
from .stage234_pilot10 import POLICY, load_manifest
from .stage2_pilot10_train import MicrobatchPolicy, construct_model
from .stage2_vector_check import geometry_bank
from .stage3_e5_training import row_layout
from .stage3_e5_pilot10_training import (KIND, INITIALIZATION, LAYOUTS, CONFIG, inputs,
    verify_code, rule_for, no_live_output)
from .stage2_model_source import strict_fp32_state
from .stage3_e5_model_source import (validate_epoch_metadata,
    validate_optimizer_and_schedule, validate_final_payload)


def owned(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT/'artifacts'):
        raise ValueError('Only trusted local workspace artifacts allowed')
    return path


def validate_record(record, *, city, layout):
    if city not in CITY_COUNTS or layout not in LAYOUTS:
        raise ValueError('Explicit pilot city and E5 layout required')
    rows = CITY_COUNTS[city]['train']//10
    steps = 100*math.ceil(rows/2048)
    required = dict(kind=KIND, status='completed',
        experiment_scope='pilot10', population_policy=POLICY, city=city, layout=layout, architecture='E3-c',
        stage2_winner_verified=False, actual_budget_matched=False,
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
                      ('initial_encoder_sha256', 64), ('initial_codebook_sha256', 64),
                      ('cost_run_sha256',64),('cost_terminal_sha256',64),('protocol_sha256',64)]:
        value = record.get(key)
        if not isinstance(value, str) or len(value) != size or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Missing producer fingerprint: '+key)
    for key in ('encoder_max_update', 'first_codebook_max_update'):
        if type(record.get(key)) not in (int, float) or not math.isfinite(record[key]) or record[key] <= 0:
            raise ValueError('Finite positive trained weight update required')


def quantized_population(dataset, layout):
    rule = rule_for(layout)
    total = sum(sum(b.count>0 for b in row_layout(row,rule)) for row in dataset)
    if total <= 0: raise ValueError('Nonempty selected TRAIN E5 support required')
    return total


def validate_payload(payload, state, record):
    validate_final_payload(payload,state,record)
    binding = {k:record[k] for k in ('layout','population_manifest_sha256','cost_run_sha256','cost_terminal_sha256','protocol_sha256')}
    if payload.get('pilot_binding')!=binding: raise ValueError('Final E5 pilot binding differs')


def load_terminal_e5_pilot10(tokenizer_path, *, city, layout, manifest_path, cost_run, cost_terminal):
    """Return frozen CPU FP32 model, selected-population source, and evidence."""
    root, manifest = owned(tokenizer_path), owned(manifest_path)
    no_live_output(root)
    fast = json.loads((root/'run.json').read_text())
    # Reject running/full/foreign runs before data or tensor deserialization.
    validate_record(fast, city=city, layout=layout)
    if (Path(fast['output']).resolve() != root or fast['experiment_id'] != root.name
            or Path(fast['population_manifest']).resolve() != manifest):
        raise ValueError('Explicit run and population paths differ')
    if sha256(manifest/'run.json') != fast['population_manifest_sha256']:
        raise ValueError('Expected pilot population fingerprint differs')
    population, arrays, hashes = load_manifest(manifest, city)
    dataset, rule, binding = inputs(city,manifest,cost_run,cost_terminal,layout)
    source = dataset.source; evidence = source['evidence']
    if (dataset.record != population or len(dataset) != fast['training_dataset_rows']
            or fast['resolved_model_config'] != source['cfg']
            or fast['train_normalization'] != population['normalization']
            or source['prepared']['normalization'] != population['normalization']
            or any(fast.get(k)!=v for k,v in binding.items())
            or fast.get('rule') != (asdict(rule) if rule else None)
            or fast.get('protocol_path') != str(ROOT/CONFIG)
            or fast.get('protocol_sha256') != sha256(ROOT/CONFIG)):
        raise ValueError('Own selected TRAIN/config/normalization/cost/rule differ')
    expected_invocation=dict(city=city,layout=layout,manifest=str(manifest),
        cost_run=str(owned(cost_run)),cost_terminal=str(owned(cost_terminal)),gpu=fast['gpu'],output=str(root))
    if fast.get('invocation') != expected_invocation:
        raise ValueError('Recorded pilot invocation differs')
    geometry_bank(source)  # Same static geometry evidence as training initialization.
    verify_code(fast,evidence)
    road_file = source['data']/'road_emb_128d.pt'
    evidence.check(road_file,source['prepared']['source_sha256'][road_file.name])
    if evidence.hashes != fast['data_source_sha256']:
        raise ValueError('Producer selected data/native-cache/cost inventory differs')
    for name, digest in hashes.items():
        if fast['data_source_sha256'].get(str(Path(name).resolve())) != digest:
            raise ValueError('Pilot selection missing from training provenance')
    for name,digest in fast['data_source_sha256'].items(): evidence.check(name,digest)
    record = evidence.record(root/'run.json')
    if record != fast: raise ValueError('Training record changed during authentication')
    evidence.check(root/'epochs.jsonl')
    epochs = [json.loads(line) for line in (root/'epochs.jsonl').read_text().splitlines()]
    complete = []
    for i in range(1, 101):
        directory = root/'checkpoints'/f'epoch_{i:03d}'
        item = evidence.record(directory/'complete.json')
        evidence.check(directory/'training.pt', item['checkpoint_sha256'])
        complete.append(item)
    validate_epoch_metadata(epochs, complete, train_rows=len(dataset))
    expected_hits = quantized_population(dataset, layout)
    if expected_hits != record['quantized_supports_per_epoch']:
        raise ValueError('Training/cost RQ support population differs')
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
        base, model = construct_model(source['cfg'], roads, 'E3-c')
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
    provenance = dict(kind='authenticated_e5_pilot10_tokenizer', city=city, layout=layout, architecture='E3-c',
        stage2_winner_verified=False, actual_budget_matched=False,
        training_run=str(root), git_revision=record['git_revision'], checkpoint_sha256=record['checkpoint_sha256'],
        population_manifest=str(manifest), population_manifest_sha256=record['population_manifest_sha256'],
        policy=POLICY, counts=selected_source['counts'], epochs_verified=100, optimizer_steps=record['optimizer_steps'],
        quantized_supports_per_epoch=expected_hits, final_state_equals_epoch100=True,
        optimizer_check=optimizer_check, verified_files=len(evidence.hashes), device='cpu', precision='float32',
        full_dispatch_allowed=False, test_dispatch_allowed=False, formal_hypothesis_result=False,
        rule=record['rule'], cost_run_sha256=record['cost_run_sha256'],cost_terminal_sha256=record['cost_terminal_sha256'],
        protocol_sha256=record['protocol_sha256'],native_cache_pinned_at_training=True,
        limitation='100 checkpoint SHA/metadata and final tensors/optimizer/RNG formats checked, not numerical training replay or resume. First99 checkpoint tensors not reloaded; CUDA RNG format only. Same deterministic cost/rule replay, no independent splitting algorithm, distortion, LLM/GPS quality, winner selection or actual-token/compute fairness. Parent full RQ only hashed as inherited data provenance, never loaded as pilot weights.')
    return model, selected_source, rule, provenance
