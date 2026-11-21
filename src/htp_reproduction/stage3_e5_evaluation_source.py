"""Evaluation-only consumer of a previously certified E5 final checkpoint.

Historical 100-epoch verification is an explicitly inherited attestation. This
consumer hashes the certificate, final weights, current code and actual inputs;
it does not repeat training-history or optimizer verification.
"""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, sha256
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_pilot10_train import construct_model
from .stage2_model_source import strict_fp32_state
from .stage2_encode_run import new_summary, add_summary, codebook_statistics
from .stage3_e5_pilot10_model_source import validate_record
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_training import no_live_output, rule_for, verify_code, code_paths
from .stage3_e5_pilot10_encoded_source import verify_code as verify_encoding_code
from .stage3_e5_pilot10_encoding import input_contract, validate_row


SCOPE = ('Historical epoch/optimizer verification inherited from SHA-pinned completed '
    'CPU certificate, not rerun. Final weights, actual consumed data/selection/cache, '
    'code and validation code shards freshly SHA-verified, with raw-input/support '
    'alignment replay and final recheck. No historical checkpoint or TRAIN-code decoding.')


def require_subset(actual, expected, *, separately_verified=()):
    additional = {str(Path(p).resolve()) for p in separately_verified}
    for name, digest in actual.items():
        if name in additional: continue
        if expected.get(name) != digest:
            raise ValueError('Consumed source differs from certified producer: '+name)


def load_evaluation(a):
    root, terminal, manifest, encoded = map(owned,
        (a.tokenizer, a.model_terminal, a.manifest, a.encoded))
    for path in (root, terminal, manifest, encoded): no_live_output(path)
    cert = json.loads((terminal/'run.json').read_text())
    required = dict(kind='stage3_e5_pilot10_tokenizer_terminal_verification', status='passed',
        experiment_id=terminal.name, city=a.city, layout=a.layout, seed=42, device='cpu',
        formal_hypothesis_result=False, full_dispatch_allowed=False, test_dispatch_allowed=False)
    if any(type(cert.get(k)) is not type(v) or cert[k] != v for k, v in required.items()):
        raise ValueError('Own passed CPU terminal certificate required')
    proof = cert['provenance']
    dataset = PilotNativeDataset(a.city, manifest, 'validation')
    source = dataset.source; e = source['evidence']; population = dataset.record
    # NativeStage2Dataset checks these files; explicitly include them in final recheck.
    cache = ROOT/f'artifacts/stage2_native/{a.city}_20261114_attempt1'
    native = e.record(cache/'run.json')
    for name, digest in native['output_sha256'].items(): e.check(cache/name, digest)
    train = e.record(root/'run.json'); validate_record(train, city=a.city, layout=a.layout)
    rule = rule_for(a.layout)
    if (proof.get('training_run') != str(root) or proof.get('population_manifest') != str(manifest)
            or proof.get('checkpoint_sha256') != train['checkpoint_sha256']
            or proof.get('git_revision') != train['git_revision']
            or proof.get('rule') != (asdict(rule) if rule else None)
            or train['resolved_model_config'] != source['cfg']
            or train['train_normalization'] != population['normalization']):
        raise ValueError('Certified final model/config/normalization/layout differs')
    e.check(manifest/'run.json', train['population_manifest_sha256'])
    e.check(root/'model.pt', train['checkpoint_sha256'])
    e.check(owned(a.cost_run)/'run.json', train['cost_run_sha256'])
    e.check(owned(a.cost_terminal)/'run.json', train['cost_terminal_sha256'])
    verify_code(train, e)
    verify_code(cert, e, code_paths(ROOT/'src/htp_reproduction/verify_stage3_e5_pilot10_tokenizer.py'))
    road = source['data']/'road_emb_128d.pt'
    e.check(road, train['road_embedding_sha256'])
    # Geometry is consumed directly by the decoder and geographic inverse.
    e.check(source['data']/'rn/edge_info.csv', source['prepared']['source_sha256']['rn/edge_info.csv'])
    evaluation_inputs = {str(source['data']/'processed_validation_traj.pkl'),
                         str(source['data']/'rn/edge_info.csv')}
    require_subset(e.hashes, cert['source_sha256'], separately_verified=evaluation_inputs)
    certificate = dict(path=str(terminal), sha256=e.check(terminal/'run.json'), git_revision=cert['git_revision'])
    if e.record(terminal/'run.json') != cert: raise ValueError('Certificate changed while loading')
    ids = {s:np.load(manifest/f'{s}_traj_ids.npy', allow_pickle=False) for s in ('train','validation')}
    source.update(population=population, population_manifest=manifest,
        parent_counts=source['counts'], counts={s:len(v) for s,v in ids.items()}, ids=ids,
        indices={s:np.load(manifest/f'{s}_raw_rows.npy', allow_pickle=False) for s in ids})
    if proof['counts'] != source['counts']: raise ValueError('Certified population count differs')
    enc = e.record(encoded/'run.json')
    required = dict(kind='stage3_e5_pilot10_encoded_corpus', status='completed', city=a.city,
        layout=a.layout, view='full_native', seed=42, population_policy=POLICY,
        data_fraction=.1, counts=source['counts'], model_provenance=proof,
        model_terminal=certificate, population_manifest=str(manifest),
        num_roads=source['cfg']['num_roads'], resolved_model_config=source['cfg'],
        full_dispatch_allowed=False, test_dispatch_allowed=False, formal_hypothesis_result=False)
    if any(type(enc.get(k)) is not type(v) or enc[k] != v for k,v in required.items()):
        raise ValueError('Completed matching native encoding certificate required')
    # The encoding manifest cannot include its own digest.
    require_subset(e.hashes, enc['source_sha256'], separately_verified=
        [encoded/'run.json', source['data']/'rn/edge_info.csv'])
    verify_encoding_code(enc, e)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base, model = construct_model(source['cfg'], torch.load(road, weights_only=True, map_location='cpu'), 'E3-c')
    strict_fp32_state(base, torch.load(root/'model.pt', weights_only=True, map_location='cpu'))
    model.eval().requires_grad_(False)
    return model, source, proof, certificate, dataset, enc


def validation_chunks(a, source, dataset, record):
    e = source['evidence']; expected = source['ids']['validation'].tolist()
    meta = record['splits']['validation']; summary = new_summary(); cursor = 0
    if (meta['status'] != 'completed' or meta['expected'] != len(expected)
            or meta['selected_unique_coverage'] is not True):
        raise ValueError('Complete selected validation coverage required')
    for i, chunk in enumerate(meta['chunks']):
        path = owned(a.encoded)/'validation'/f'chunk_{i:06d}.jsonl'
        if Path(chunk['path']).resolve() != path: raise ValueError('Encoded shard path differs')
        e.check(path, chunk['sha256'])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (len(rows) != min(2048,len(expected)-cursor) or len(rows) != chunk['rows']
                or [r['traj_id'] for r in rows] != expected[cursor:cursor+2048]):
            raise ValueError('Native validation identity/order differs')
        payload = [dataset[j] for j in range(cursor,cursor+len(rows))]
        for row,item in zip(rows,payload,strict=True):
            validate_row(row,view='full_native',layout=a.layout,num_roads=source['cfg']['num_roads'])
            contract = input_contract(item,view='full_native',layout=a.layout,num_roads=source['cfg']['num_roads'])
            if any(row.get(k) != v for k,v in contract.items()):
                raise ValueError('Cached code raw-input/support alignment differs')
        add_summary(summary,rows); cursor += len(rows)
        yield rows,payload
    summary['codebook_statistics'] = codebook_statistics(summary['codebook_hits'])
    if cursor != len(expected) or summary != meta['summary']:
        raise ValueError('Replayed validation coverage/grammar/accounting differs')
