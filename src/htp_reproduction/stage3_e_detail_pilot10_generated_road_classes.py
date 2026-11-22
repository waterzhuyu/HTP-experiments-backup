"""Score road-class lateral offset variances on sealed E-detail generations."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import wasserstein_distance
import shapely

from .common import ROOT, dump_json, revision, sha256
from .stage2_generation_decode_run import DECODE_SCHEMA
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import (
    PortablePredictions, checked_decoded, native_assets, required, score_decoded,
)
from .stage2_pilot10_task_corpus import pin
from .stage3_e_detail_pilot10_generation import HEADS, TRAIN_EXTRAS
from .stage3_e_detail_pilot10_metrics import projected_lateral
from .stage3_e5_pilot10_training import code_paths, verify_code

SOURCE_MODULE = 'htp_reproduction.stage3_e_detail_pilot10_generation'
SOURCE_FILE = ROOT/'src/htp_reproduction/stage3_e_detail_pilot10_generation.py'
INPUT_PATHS = ('inference-run', 'sft-verification', 'snapshot', 'decode-run', 'heads-run', 'output')
INPUT_HASHES = ('inference-sha256', 'sft-verification-sha256', 'snapshot-sha256', 'decode-sha256', 'heads-sha256')
CLASS_COLUMN = {'chengdu': 'road_type', 'porto': 'highway_type'}
SPARSE_POINTS = 30


def source_arguments(command, detail):
    if command[:6] != ['uv', 'run', '--frozen', 'python', '-m', SOURCE_MODULE]:
        raise ValueError('Expected exact generated-detail producer command')
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for name in INPUT_PATHS:
        parser.add_argument('--'+name, type=Path, required=True)
    for name in INPUT_HASHES:
        parser.add_argument('--'+name, required=True)
    options = parser.parse_args(command[6:])
    if owned(options.output) != detail:
        raise ValueError('Generated-detail receipt path differs')
    return options


def class_vectors(rows, classes, geometry, scale):
    live = [row for row in rows if row.get('status', 'decoded') == 'decoded']
    if not live:
        raise ValueError('No geometry for lateral projection')
    coords = np.concatenate([np.asarray(row['gps_traj']) for row in live])
    ids = np.concatenate([np.asarray(row['road_traj']) for row in live])
    if (coords.shape != (ids.size, 2) or ids.dtype.kind not in 'iu' or ids.ndim != 1
            or len(ids) == 0 or (ids < 0).any() or (ids >= len(classes)).any()
            or not np.isfinite(coords).all()):
        raise ValueError('Invalid GPS or assigned road for lateral projection')
    offset = projected_lateral(coords, ids, geometry, scale)
    if not np.isfinite(offset).all():
        raise ValueError('Nonfinite lateral projection')
    group = classes[ids]
    return {name: offset[group == name] for name in np.unique(group)}


def compare_classes(reference, generated):
    result = {}
    empty = np.empty(0)
    for name in sorted(reference.keys() | generated.keys()):
        ref, gen = reference.get(name, empty), generated.get(name, empty)
        result[name] = dict(
            real_points=len(ref), generated_points=len(gen),
            sparse=min(len(ref), len(gen)) < SPARSE_POINTS,
            real_mean_m=float(ref.mean()) if len(ref) else None,
            generated_mean_m=float(gen.mean()) if len(gen) else None,
            real_variance_m2=float(ref.var()) if len(ref) else None,
            generated_variance_m2=float(gen.var()) if len(gen) else None,
            wasserstein_m=float(wasserstein_distance(ref, gen)) if len(ref) and len(gen) else None)
    return result


def load_arm(base, specs, baseline, evidence):
    rows = []
    for i, item in enumerate(specs):
        path = base/f'chunk_{i:06d}.parquet'
        if Path(item['path']) != path:
            raise ValueError('Detail shard has unexpected owner')
        evidence.check(path, item['sha256'])
        part = pq.read_table(path)
        if part.num_rows != item['rows'] or not part.schema.equals(DECODE_SCHEMA, check_metadata=False):
            raise ValueError('Detail shard row count or schema differs')
        rows.extend(part.to_pylist())
    support = set(DECODE_SCHEMA.names) - {'gps_traj', 'decode_seconds'}
    for original, replacement in zip(baseline, rows, strict=True):
        if any(original[key] != replacement[key] for key in support):
            raise ValueError('Replacement detail changed public support or failure state')
        if (original['status'] == 'decoded'
                and len(original['gps_traj']) != len(replacement['gps_traj'] or [])):
            raise ValueError('Replacement detail changed generated point count')
        if original['status'] != 'decoded' and replacement['gps_traj'] != original['gps_traj']:
            raise ValueError('Replacement detail added geometry to a failed trip')
    return rows


def execute(args, record):
    receipt = args.detail_run/'run.json'
    if sha256(receipt) != args.detail_sha256:
        raise ValueError('Generated-detail receipt does not match the supplied digest')
    detail = json.loads(receipt.read_text())
    required(detail, dict(kind='stage3_e_detail_pilot10_generation', status='completed',
        phase='completed', seed=42, test_dispatch_allowed=False, training_steps=0))
    city = detail['city']
    options = source_arguments(detail['command'], args.detail_run)
    raw = PortablePredictions(options)
    _, source = native_assets(raw)
    evidence = raw.evidence
    evidence.check(receipt, args.detail_sha256)
    evidence.check(args.detail_run/'metrics.json', detail['metrics_sha256'])
    verify_code(detail, evidence, paths=sorted(set(code_paths(SOURCE_FILE)) | TRAIN_EXTRAS))
    required(raw.record, dict(city=city, variant='E3-c', task='given_route'))
    required(detail, dict(source_inference_run_sha256=options.inference_sha256,
                          source_decode_run_sha256=options.decode_sha256,
                          source_heads_sha256=options.heads_sha256, requested=len(raw.population)))
    record['source_inference_run_sha256'] = options.inference_sha256
    decode = checked_decoded(options.decode_run, options.decode_sha256, raw, source, record)
    baseline = list(score_decoded(raw, source, decode))
    if (len(baseline) != detail['requested']
            or sum(r['status'] == 'decoded' for r in baseline) != detail['qualified_generation_pairs']
            or tuple(detail['shards']) != HEADS):
        raise ValueError('Source generation coverage is inconsistent')
    arms = {'cartesian': baseline}
    for name in HEADS:
        arms[name] = load_arm(args.detail_run/name, detail['shards'][name], baseline, evidence)
    # Reference access occurs only after all saved generated predictions are authenticated.
    road_file = source['data']/'rn/edge_info.csv'
    evidence.check(road_file, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(road_file)
    classes = roads[CLASS_COLUMN[city]].fillna('unknown').astype(str).to_numpy()
    geometry = [np.asarray(shapely.from_wkt(wkt).coords) for wkt in roads.geometry]
    scale = np.asarray(detail['meter_scale'])
    if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid source lateral projection scale')
    reference = reference_rows(source, 'validation')
    if [r['traj_id'] for r in reference] != [r['traj_id'] for r in baseline]:
        raise ValueError('Reference and source generated requests differ')
    pin(evidence, source['evidence'].hashes)
    ref_class = class_vectors(reference, classes, geometry, scale)
    groups = {name: compare_classes(ref_class, class_vectors(rows, classes, geometry, scale))
              for name, rows in arms.items()}
    base = groups['cartesian']
    if any(set(arm) != set(base) or any(
        (result['real_points'], result['generated_points']) !=
        (base[group]['real_points'], base[group]['generated_points'])
        for group, result in arm.items()) for arm in groups.values()):
        raise ValueError('Road class denominators differ between source decode and replacements')
    evidence.recheck()
    metrics = dict(city=city, road_class_column=CLASS_COLUMN[city], requested=len(baseline),
        valid_generated_trips=decode['decoded_samples'], failures=decode['failures'],
        reference_points=sum(map(len, ref_class.values())), generated_points=decode['generated_points'],
        meters_per_degree=scale.tolist(), sparse_below_points_per_side=SPARSE_POINTS,
        variance='Point-weighted population variance, ddof=0, of signed lateral offset in squared metres.',
        alignment='Each population uses its own assigned roads. No trip/point warping or adjustment of categories.',
        scope='Descriptive fixed 10% VAL, same support and failure states across all generated arms.',
        arms=groups)
    dump_json(args.output/'metrics.json', metrics)
    record.update(city=city, requested=len(baseline), valid_generated_trips=decode['decoded_samples'],
        reference_points=metrics['reference_points'], generated_points=metrics['generated_points'],
        road_classes=len(base), source_sha256=evidence.hashes.copy(),
        metrics_sha256=sha256(args.output/'metrics.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detail-run', type=Path, required=True)
    parser.add_argument('--detail-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Road-class characterization is CPU-only')
    args.detail_run, args.output = owned(args.detail_run), owned(args.output)
    git = revision()
    hashes = {name: sha256(ROOT/name) for name in sorted(set(code_paths(__file__)) | TRAIN_EXTRAS)}
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(kind='stage3_e_detail_pilot10_generated_road_classes', status='running',
        git_revision=git, seed=42, data_fraction=.1, split='validation', gpu_hours=0,
        training_steps=0, formal_hypothesis_result=False, test_dispatch_allowed=False,
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
        source_detail_run=str(args.detail_run), source_detail_run_sha256=args.detail_sha256,
        source_code_sha256=hashes, started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(args.output/'run.json', record)
    try:
        execute(args, record)
        if any(sha256(ROOT/name) != digest for name, digest in hashes.items()):
            raise ValueError('Road-class scoring code changed')
        record['status'] = 'completed'
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output/'run.json', record)


if __name__ == '__main__':
    main()
