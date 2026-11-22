"""Compare E3-a E-detail heads on the same authentic given-route VAL generation."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
import torch

from .common import ROOT, dump_json, revision, sha256
from .official_metrics import official
from .stage2_generation_decode import EmittedDecoder, inverse_gps
from .stage2_generation_decode_run import DECODE_SCHEMA
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import write_prediction_shard
from .stage2_pilot10_decoded_source import validate_decoded_support
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import PortablePredictions, checked_decoded, native_assets, required
from .stage3_e5_pilot10_cost import cpu_slot
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_detail_pilot10_features import RADIUS, continuity, tangent_frame
from .stage3_e_detail_pilot10_generation import (
    DETAIL_SAMPLE_SEED, GATE, GENERATE_FIELDS, TRAIN_EXTRAS, gate_values, lateral_stats,
    sample_heads, width_score,
)
from .stage3_e_detail_pilot10_heads import FlowHead, LocalHead
from .stage3_e_detail_pilot10_train import HEADS, compare, utcnow
from . import stage3_e_detail_pilot10_e3a_train as fit


def load_heads(args, raw, model):
    evidence = raw.evidence
    path = args.heads_run / 'run.json'
    evidence.check(path, args.heads_sha256)
    record = json.loads(path.read_bytes())
    required(record, dict(kind='stage3_e_detail_pilot10_e3a_head_comparison', variant='E3-a',
        status='completed', city=raw.record['city'], seed=42, data_fraction=.1,
        test_dispatch_allowed=False, model_provenance=raw.record['model_provenance'], heads=list(HEADS)))
    verify_code(record, evidence, paths=sorted(set(code_paths(fit.__file__)) | TRAIN_EXTRAS))
    if set(record['head_runs']) != set(HEADS):
        raise ValueError('All four fitted heads required')
    trunk = model.dxy_head[0].state_dict()
    models = {}
    for kind in HEADS:
        spec = record['head_runs'][kind]
        folder = args.heads_run / kind
        if owned(spec['path']) != folder:
            raise ValueError('Head belongs to a different fit')
        manifest = folder / 'run.json'
        evidence.check(manifest, spec['run_sha256'])
        head = json.loads(manifest.read_bytes())
        required(head, dict(kind='stage3_e_detail_pilot10_head', variant='E3-a', status='completed',
            city=record['city'], head=kind, seed=42, test_dispatch_allowed=False,
            source_features_sha256=record['source_features_sha256'], model_provenance=record['model_provenance']))
        file = folder / 'head.pt'
        if head['checkpoint_sha256'] != head['output_sha256'][file.name]:
            raise ValueError('Head checkpoint digests disagree')
        evidence.check(file, head['checkpoint_sha256'])
        # Trusted experiment files include the producing TorchVersion.
        saved = torch.load(file, map_location='cpu', weights_only=False)
        required(saved, dict(head=kind))
        required(saved['config'], dict(variant='E3-a', model_provenance=record['model_provenance'],
            source_features_sha256=record['source_features_sha256']))
        module = FlowHead(trunk['weight'].shape[1]) if kind == 'flow' else LocalHead(kind, trunk)
        module.load_state_dict(saved['state'], strict=True)
        if any(not torch.isfinite(p).all() for p in module.parameters()):
            raise ValueError('Nonfinite fitted head weights')
        models[kind] = module.eval().requires_grad_(False)
    return models


def generated_occurrences(percent, road_lengths, norm):
    fractions = np.cumsum(road_lengths) / sum(road_lengths)
    progress = (percent * norm['std_percent_dist'] + norm['mean_percent_dist']).cumsum()
    progress = np.clip(np.abs(progress), 0.0, 0.9999999)
    return np.searchsorted(fractions, progress, side='right')


def capture_generated(decoder, row, saved, geometry, road_lengths, scale):
    emitted = {key: row[key] for key in GENERATE_FIELDS}
    hidden, progress = [], []
    hooks = [decoder.model.dxy_head.register_forward_pre_hook(lambda _, inp: hidden.append(inp[0])),
             decoder.model.percent_head.register_forward_hook(lambda _, inp, out: progress.append(out))]
    try:
        replay = decoder.decode(emitted)
    finally:
        for hook in hooks:
            hook.remove()
    for field in ('gps_traj', 'road_traj', 'timestamps_s'):
        if not np.array_equal(replay[field], np.asarray(saved[field])):
            raise ValueError('Cartesian replay differs from the authenticated E3-a decode')
    n = len(replay['timestamps_s'])
    if (len(hidden) != 1 or len(progress) != 1 or hidden[0].ndim != 2
            or hidden[0].shape[0] != n or progress[0].shape != (n, 1)
            or not torch.isfinite(hidden[0]).all()):
        raise ValueError('Frozen point features differ from actual E3-a emitted support')
    percent = progress[0][:, 0].numpy()
    norm = decoder.normalization
    route = np.asarray(emitted['given_route'], dtype=np.int64)
    mean = np.array([norm['mean_dx'], norm['mean_dy']])
    std = np.array([norm['std_dx'], norm['std_dy']])
    center = inverse_gps([dict(traj_id=row['traj_id'], pred_percent=percent,
        pred_dxy=np.broadcast_to(-mean/std, (n, 2)), gen_road_seq=route,
        real_road_seq=[])], norm, decoder.roads)[0]
    occurrence = generated_occurrences(percent, [road_lengths[i] for i in route], norm)
    if not np.array_equal(route[occurrence], replay['road_traj']) or not np.array_equal(
            center['road_traj'], replay['road_traj']):
        raise ValueError('Offset replay changed route progress or assigned road')
    basis = tangent_frame(center['gps_traj'], center['road_traj'], geometry, scale)
    gap, reset = continuity(occurrence, replay['timestamps_s'], decoder.cadence)
    return hidden[0], center['gps_traj'], basis, torch.from_numpy(gap), torch.from_numpy(reset)


def sample_population(args, run, raw, decoded, decoder, heads, geometry, road_lengths, scale):
    baseline = []
    for kind in HEADS:
        (args.output / kind).mkdir()
    for i, (chunk, spec) in enumerate(zip(raw.chunks(), decoded['shards'], strict=True)):
        raw.evidence.check(spec['path'], spec['sha256'])
        original = pq.read_table(spec['path'])
        if original.num_rows != len(chunk) or not original.schema.equals(DECODE_SCHEMA, check_metadata=False):
            raise ValueError('Unexpected Cartesian decode shard')
        arms = {kind: [] for kind in HEADS}
        for row, saved in zip(chunk, original.to_pylist(), strict=True):
            validate_decoded_support(saved, row, num_roads=len(decoder.roads), city=run['city'], variant='E3-a')
            baseline.append(saved)
            if saved['status'] != 'decoded':
                for values in arms.values():
                    values.append(saved)
                continue
            features = capture_generated(decoder, row, saved, geometry, road_lengths, scale)
            for kind, generated in sample_heads(heads, row, saved, features, scale):
                arms[kind].append(generated)
        for kind, rows in arms.items():
            file = args.output / kind / f'chunk_{i:06d}.parquet'
            write_prediction_shard(file, rows, DECODE_SCHEMA)
            run['shards'][kind].append(dict(path=str(file), rows=len(rows), sha256=sha256(file)))
        run['processed'] = len(baseline)
        dump_json(args.output / 'run.json', run)
        print(f'Generated details for {len(baseline)} of {run["requested"]}', flush=True)
    if len(baseline) != decoded['completed_samples'] or raw.audit != decoded['prediction_audit']:
        raise ValueError('Full VAL population did not reproduce its authenticated generation audit')
    return baseline


@torch.no_grad()
def execute(args, run):
    raw = PortablePredictions(args)
    required(raw.record, dict(variant='E3-a', task='given_route'))
    model, source = native_assets(raw)
    city = raw.record['city']
    decoded = checked_decoded(args.decode_run, args.decode_sha256, raw, source, run)
    heads = load_heads(args, raw, model)
    norm, mbr = source['prepared']['normalization'], source['cfg']['mbr']
    file = source['data'] / 'rn/edge_info.csv'
    raw.evidence.check(file, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(file)
    lines = [shapely.from_wkt(wkt) for wkt in roads.geometry]
    geometry = [np.asarray(line.coords) for line in lines]
    lengths = [line.length for line in lines]
    mid = (mbr['min_lat'] + mbr['max_lat']) / 2
    scale = RADIUS * np.pi / 180 * np.array([np.cos(np.deg2rad(mid)), 1.])
    decoder = EmittedDecoder(model, roads, mbr, norm, variant='E3-a', city=city)
    run.update(city=city, phase='sample_generated_details', requested=decoded['completed_samples'],
               meter_scale=scale.tolist(), normalization=norm, shards={kind: [] for kind in HEADS})
    baseline = sample_population(args, run, raw, decoded, decoder, heads, geometry, lengths, scale)

    run['phase'] = 'score_sealed_generated_details'
    dump_json(args.output / 'run.json', run)
    references = reference_rows(source, 'validation')
    ref, ref_corr = lateral_stats(references, geometry, scale)
    ref_pr = official.eval_gps2road_distance([r['gps_traj'] for r in references],
                                            [r['road_traj'] for r in references], roads)
    result = {}
    for kind in ('cartesian', *HEADS):
        rows = baseline
        if kind != 'cartesian':
            rows = []
            for spec in run['shards'][kind]:
                raw.evidence.check(spec['path'], spec['sha256'])
                rows.extend(pq.read_table(spec['path']).to_pylist())
        score = score_generated_population(references, rows, roads, city)
        if score['decoded_samples'] != decoded['decoded_samples'] or score['failure_reasons'] != decoded['failures']:
            raise ValueError('Generation support or failure denominators changed between heads')
        result[kind] = width_score(score, rows, (ref, ref_corr, ref_pr), roads, geometry, scale)
        print(json.dumps(dict(head=kind, **gate_values(result[kind]))), flush=True)
    gate = compare(gate_values(result['ar1']), gate_values(result['flow']), GATE['improve'], GATE['protect'])
    metrics = dict(arms=result, flow_vs_ar1_generated=gate, pointwise_rmse_applicable=False,
        scope='Same authenticated E3-a tokens, public route, point/time support and failure denominators.',
        sampling_resets='Trip starts, decoded route occurrence changes and equal timestamps.',
        acf_alignment='Point-index lags within independently assigned contiguous road IDs and strictly rising times.',
        decode_time_convention='Archived Cartesian decoding time plus CPU draw and GPS reconstruction time.')
    out = args.output / 'metrics.json'
    dump_json(out, metrics)
    raw.evidence.recheck()
    run.update(status='completed', phase='completed', metrics_sha256=sha256(out), source_sha256=raw.evidence.hashes,
               qualified_generation_pairs=decoded['decoded_samples'], flow_vs_ar1_generated=gate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inference-run', 'sft-verification', 'snapshot', 'decode-run', 'heads-run', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('inference-sha256', 'sft-verification-sha256', 'snapshot-sha256', 'decode-sha256', 'heads-sha256'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU-only frozen generation scoring')
    args.output, args.heads_run = owned(args.output), owned(args.heads_run)
    git = revision()
    torch.set_num_threads(1)
    hashes = {k: sha256(ROOT / k) for k in sorted(set(code_paths(__file__)) | TRAIN_EXTRAS)}
    with cpu_slot():
        args.output.mkdir(parents=True, exist_ok=False)
        run = dict(kind='stage3_e_detail_pilot10_e3a_generation', variant='E3-a', status='running',
            phase='authenticate', seed=42, detail_sample_seed=DETAIL_SAMPLE_SEED, gate_definition=GATE,
            training_steps=0, inference_gpu_hours=0, test_dispatch_allowed=False,
            source_inference_run_sha256=args.inference_sha256, source_heads_sha256=args.heads_sha256,
            git_revision=git, source_code_sha256=hashes, started_utc=utcnow(),
            command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
        dump_json(args.output / 'run.json', run)
        try:
            execute(args, run)
            if any(sha256(ROOT / k) != v for k, v in hashes.items()):
                raise ValueError('E-detail generation code changed')
        except BaseException:
            run.update(status='failed', error=traceback.format_exc())
            raise
        finally:
            run['finished_utc'] = utcnow()
            dump_json(args.output / 'run.json', run)


if __name__ == '__main__':
    main()
