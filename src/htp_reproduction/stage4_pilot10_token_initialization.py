"""Prepare norm-matched random and codebook-projected initialization for RQ token rows."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_codec import PREFIXES, SIZES
from .stage2_pilot10_model_source import owned, validate_record
from .stage2_pilot10_portable_sft_run import REFERENCE, REFERENCE_SHA
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage3_e5_pilot10_training import code_paths, verify_code

KIND = 'stage4_pilot10_new_token_initialization'
SCHEMES = ('random', 'projected')
SEED = 42
WIDTH = 64
ROW_FILE = 'initial_rows.npz'


def token_ids(vocabulary):
    token_to_id = dict(zip(vocabulary['added_tokens'], vocabulary['added_ids'], strict=True))
    return [token_to_id[f'<{prefix}_{i}>'] for prefix, n in zip(PREFIXES, SIZES, strict=True) for i in range(n)]


def matrices(codes, hidden, rms):
    if (codes.shape != (sum(SIZES), WIDTH) or not np.isfinite(codes).all()
            or hidden < WIDTH or not math.isfinite(rms) or rms <= 0):
        raise ValueError('Finite RQ codebooks and a compatible embedding size required')
    projection_seed, control_seed = np.random.SeedSequence(SEED).spawn(2)
    q, r = np.linalg.qr(np.random.default_rng(projection_seed).standard_normal((hidden, WIDTH)), mode='reduced')
    q *= np.where(np.diag(r) < 0., -1., 1.)
    orthogonal_error = float(np.max(np.abs(q.T @ q - np.eye(WIDTH))))
    if orthogonal_error > 1e-12:
        raise ValueError('Projection must preserve the codebook geometry up to common scaling')
    projected = codes @ q.T
    lengths = np.linalg.norm(projected, axis=1)
    if np.any(lengths == 0.):
        raise ValueError('Each RQ row requires a direction in both controls')
    scale = rms / float(np.sqrt(np.mean(lengths ** 2)))
    projected *= scale
    random = np.random.default_rng(control_seed).standard_normal(projected.shape)
    random *= (lengths * scale / np.linalg.norm(random, axis=1))[:, None]
    random, projected = random.astype(np.float32), projected.astype(np.float32)
    max_difference = float(np.max(np.abs(np.linalg.norm(random, axis=1) - np.linalg.norm(projected, axis=1))))
    return random, projected, dict(global_scale=scale, target_rms_l2=rms, max_row_norm_difference=max_difference,
                                   orthogonality_max_abs_error=orthogonal_error)


def train_packet(path, digest, evidence):
    receipt = path / 'run.json'
    evidence.check(receipt, digest)
    record = evidence.record(receipt)
    if (record.get('kind') != 'stage4_pilot10_train_packet' or record.get('status') != 'completed'
            or record.get('test_dispatch_allowed') is not False or record.get('only_train') is not True
            or record.get('seed') != SEED):
        raise ValueError('Complete TRAIN-only H4 packet required')
    exporter = ROOT / 'src/htp_reproduction/stage4_pilot10_train_packet.py'
    verify_code(record, evidence, paths=code_paths(exporter))
    vocabulary = path / 'shared_vocabulary.json'
    evidence.check(vocabulary, record['output_sha256']['shared_vocabulary.json'])
    return record, evidence.record(vocabulary)


def source_codebook(packet, evidence):
    city, variant = packet['city'], packet['variant']
    slug = variant.lower().replace('-', '')
    suffix = f'stage2_{city}_{slug}_pilot10_given_route_corpus'
    receipt = ROOT / 'artifacts/checks' / (suffix + '_terminal_seed42_attempt1.json')
    source = ROOT / 'artifacts/stage2_tasks' / (suffix + '_seed42_attempt1')
    for path in (receipt, source / 'run.json'):
        evidence.check(path, packet['source_sha256'][str(path)])
    proof = evidence.record(receipt)
    corpus = evidence.record(source / 'run.json')
    model = corpus['model_provenance']
    if (proof.get('kind') != 'stage2_pilot10_task_terminal_verification' or proof.get('status') != 'passed'
            or proof.get('city') != city or proof.get('variant') != variant or proof.get('task') != 'given_route'
            or proof.get('test_dispatch_allowed') is not False
            or proof.get('selected_unique_coverage') != corpus['counts']['train'] + corpus['counts']['validation']
            or proof['source_run_sha256'] != evidence.hashes[str(source / 'run.json')]
            or proof['model_provenance'] != model or model['final_state_equals_epoch100'] is not True):
        raise ValueError('Independently certified native tokenizer required')
    producer = owned(model['training_run'])
    record = evidence.record(producer / 'run.json')
    validate_record(record, city=city, variant=variant)
    if (record['checkpoint_sha256'] != model['checkpoint_sha256']
            or record['population_manifest_sha256'] != model['population_manifest_sha256']):
        raise ValueError('Tokenizer training provenance differs from the task certificate')
    path = producer / 'model.pt'
    evidence.check(path, model['checkpoint_sha256'])
    state = torch.load(path, weights_only=True, map_location='cpu')
    tables = []
    for i, n in enumerate(SIZES):
        table = state[f'rq_quant.codebooks.{i}.codebook.weight']
        if tuple(table.shape) != (n, WIDTH) or not torch.is_floating_point(table):
            raise ValueError('Codebook row order, size, or geometry differs')
        tables.append(table.double().numpy())
    return np.concatenate(tables), model, path


def prepare(a, r):
    evidence = Evidence()
    packet, vocabulary = train_packet(a.packet, a.packet_sha256, evidence)
    codes, source, model_path = source_codebook(packet, evidence)
    evidence.check(REFERENCE, REFERENCE_SHA)
    base = evidence.record(REFERENCE)['checkpoint_contract']
    config_path = BASE_MODEL / 'config.json'
    evidence.check(config_path, base['base_model_files_sha256']['config.json'])
    config = evidence.record(config_path)
    if base['base_model'] != str(BASE_MODEL) or config['model_type'] != 'qwen3' or not config['tie_word_embeddings']:
        raise ValueError('Fixed Qwen3 tied embedding space required')
    hidden = config['hidden_size']
    random, projected, stats = matrices(codes, hidden, config['initializer_range'] * math.sqrt(hidden))
    path = a.output / ROW_FILE
    with path.open('xb') as f:
        np.savez(f, token_ids=np.asarray(token_ids(vocabulary), dtype=np.int64), random=random, projected=projected)
    evidence.recheck()
    r.update(city=packet['city'], variant=packet['variant'], rows=len(projected), hidden_size=hidden,
             codebook_width=WIDTH, codebook_sizes=list(SIZES), tokenizer_model=str(model_path),
             tokenizer_model_sha256=source['checkpoint_sha256'], cfg_sha256=evidence.hashes[str(config_path)],
             initialization_stats=stats, row_file=ROW_FILE, row_sha256=sha256(path), source_sha256=evidence.hashes.copy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--packet-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Token initialization planning is CPU only')
    torch.set_num_threads(1)
    a.packet, a.output = owned(a.packet), owned(a.output)
    r = dict(kind=KIND, status='running', seed=SEED, split='train', schemes=list(SCHEMES), gpu_hours=0,
             test_dispatch_allowed=False, packet=str(a.packet), packet_sha256=a.packet_sha256,
             git_revision=revision(), source_code_sha256={p: sha256(ROOT / p) for p in code_paths(__file__)},
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output / 'run.json', r)
    try:
        prepare(a, r)
        if any(sha256(ROOT / p) != digest for p, digest in r['source_code_sha256'].items()):
            raise ValueError('Initialization source changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['ended_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
