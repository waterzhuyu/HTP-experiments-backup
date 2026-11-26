"""Frozen E5 native-VAL rate/distortion, with explicit oracle point support."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np
import pandas as pd
import shapely
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_generation_decode import inverse_gps
from .stage2_vector_check import geometry_bank
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_training import LAYOUTS, code_paths
from .stage3_e5_evaluation_source import load_evaluation, validation_chunks, SCOPE


NATIVE_RECONSTRUCTION_LOCK = 'stage3_e5_pilot10_native_reconstruction_cpu.lock'


@contextmanager
def reconstruction_slot():
    # Frozen, single-threaded decoding reads certified inputs. Keep one scorer
    # per host without blocking the shared fit/encoding/verification worker.
    path = ROOT / 'artifacts' / 'gpu_locks' / NATIVE_RECONSTRUCTION_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def point_errors(reference, prediction):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] != 2 or not len(a):
        raise ValueError('Exact nonempty native point alignment required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite geographic coordinates')
    ar, br = np.deg2rad(a), np.deg2rad(b)
    d = br-ar
    h = np.sin(d[:, 1]/2)**2 + np.cos(ar[:, 1])*np.cos(br[:, 1])*np.sin(d[:, 0]/2)**2
    return 2*6371000.*np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def local_sl(points, geometry, origin):
    """Signed offset and arclength on one directed edge, in a local metric plane."""
    scale = np.array([np.cos(np.deg2rad(origin[1])), 1.])*6371000.*np.pi/180
    line = (np.asarray(geometry, dtype=np.float64)-origin)*scale
    pts = (np.asarray(points, dtype=np.float64)-origin)*scale
    vectors = np.diff(line, axis=0)
    squared = (vectors**2).sum(1)
    valid = squared > 0
    if not valid.any():
        raise ValueError('Road has no nonzero geometric segment')
    starts, vectors, squared = line[:-1][valid], vectors[valid], squared[valid]
    lengths = np.sqrt(squared)
    previous = np.r_[0., np.cumsum(lengths)[:-1]]
    delta = pts[:, None]-starts[None]
    fraction = np.clip((delta*vectors[None]).sum(-1)/squared, 0, 1)
    residual = delta-fraction[:, :, None]*vectors[None]
    selected = np.argmin((residual**2).sum(-1), axis=1)
    idx = np.arange(len(pts)); t = vectors[selected]/lengths[selected, None]
    r = residual[idx, selected]
    return np.column_stack((previous[selected]+fraction[idx, selected]*lengths[selected],
                            t[:, 0]*r[:, 1]-t[:, 1]*r[:, 0]))


def matched_sl_errors(reference, prediction, route, occurrence, geometries):
    point_errors(reference, prediction)  # Validate before projection.
    route, occurrence = np.asarray(route), np.asarray(occurrence)
    if (occurrence.shape != (len(reference),) or occurrence.dtype.kind not in 'iu'
            or np.any(occurrence < 0) or np.any(occurrence >= len(route))):
        raise ValueError('Reference road occurrence must cover every native point')
    result = np.empty((len(reference), 2))
    for slot in np.unique(occurrence):
        use = occurrence == slot
        geo = geometries[int(route[slot])]
        origin = np.asarray(geo[0], dtype=np.float64)
        result[use] = local_sl(np.asarray(prediction)[use], geo, origin)-local_sl(np.asarray(reference)[use], geo, origin)
    return result


@torch.no_grad()
def decode_native(model, encoded, geometry, geometry_lengths):
    """Consume cached complete RQ tuples plus TRUE counts/route; never generation."""
    codes = torch.tensor(encoded['codes'], dtype=torch.long)
    counts = torch.tensor(encoded['block_counts'], dtype=torch.long)
    route = torch.tensor(encoded['route'], dtype=torch.long)
    if (codes.ndim != 2 or codes.shape[1] != 4 or len(codes) != len(counts)
            or not len(counts) or torch.any(counts < 1)
            or int(counts.sum()) != encoded['selected_points']):
        raise ValueError('Native code/count support differs')
    books = model.backbone.rq_quant.codebooks
    if any(torch.any(codes[:, i] < 0) or torch.any(codes[:, i] >= b.codebook.weight.shape[0])
           for i, b in enumerate(books)):
        raise ValueError('Code outside trained book')
    q = model.backbone.rq_quant.encode(codes.T)
    p, xy, mask = model.decode_blocks(q, counts, torch.zeros_like(counts),
        route[None]+1, geometry[route], geometry_lengths[route])
    pred_p, pred_xy = p[mask].numpy(), xy[mask].numpy()
    if len(pred_p) != encoded['selected_points'] or not np.isfinite(pred_p).all() or not np.isfinite(pred_xy).all():
        raise ValueError('Invalid frozen native decoder output')
    return dict(traj_id=encoded['traj_id'], gen_road_seq=route.numpy(), real_road_seq=[],
                pred_percent=pred_p, pred_dxy=pred_xy)


def error_summary(errors):
    e = np.concatenate(errors)
    return dict(points=len(e), mean_m=float(e.mean()), rmse_m=float(np.sqrt(np.mean(e**2))),
        quantiles_m={str(q):float(np.quantile(e, q)) for q in [.5, .9, .95, .99, 1.]},
        equal_trip_mean_m=float(np.mean([x.mean() for x in errors])))


def execute(a, output, record):
    model, source, proof, certificate, dataset, encoded = load_evaluation(a)
    record.update(phase='decode_validation', model_provenance=proof,
        authentication_scope=SCOPE,
        model_terminal=certificate, model_config=source['cfg'],
        normalization=source['population']['normalization'], source_sha256=source['evidence'].hashes,
        expected_samples=source['counts']['validation'], processed_samples=0)
    dump_json(output/'run.json', record)
    geometry, geometry_lengths = geometry_bank(source)
    roads = pd.read_csv(source['data']/'rn/edge_info.csv')
    geometries = [np.asarray(shapely.from_wkt(w).coords) for w in roads.geometry]
    norm = source['population']['normalization']
    all_errors, oracle_errors, local_errors, tokens = [], [], [], []
    p_squared, xy_squared, points = 0., 0., 0
    started = time.monotonic()
    with (output/'per_trip.jsonl').open('x') as log:
        for chunk, payload in validation_chunks(a, source, dataset, encoded):
            if len(payload) != len(chunk):
                raise ValueError('Encoded/reference shard length differs')
            for row, item in zip(chunk, payload, strict=True):
                truth = item['record']
                if row['traj_id'] != int(truth['traj_id']) or row['route'] != list(truth['path']):
                    raise ValueError('Reference identity/route differs')
                pred = decode_native(model, row, geometry, geometry_lengths)
                gps = inverse_gps([pred], norm, roads)[0]['gps_traj']
                e = point_errors(truth['gps_seq'], gps)
                sl = matched_sl_errors(truth['gps_seq'], gps, truth['path'], item['occurrence'], geometries)
                target_p = (np.asarray(truth['percent_dist'])-norm['mean_percent_dist'])/norm['std_percent_dist']
                target_xy = (np.asarray(truth['dxy'])-[norm['mean_dx'], norm['mean_dy']])/[norm['std_dx'], norm['std_dy']]
                oracle = dict(pred, pred_percent=target_p, pred_dxy=target_xy)
                oe = point_errors(truth['gps_seq'], inverse_gps([oracle], norm, roads)[0]['gps_traj'])
                p_squared += float(np.sum((pred['pred_percent']-target_p)**2))
                xy_squared += float(np.sum((pred['pred_dxy']-target_xy)**2)); points += len(e)
                rate = len(re.findall(r'<[^>]+>', row['input_text']))+1  # Existing atomic grammar + EOS.
                all_errors.append(e); oracle_errors.append(oe); local_errors.append(sl); tokens.append(rate)
                log.write(json.dumps(dict(traj_id=row['traj_id'], points=len(e), rq_tuples=len(row['codes']),
                    target_tokens=rate, gps_mean_m=float(e.mean()), gps_mse_m2=float(np.mean(e**2)),
                    s_mse_m2=float(np.mean(sl[:, 0]**2)), l_mse_m2=float(np.mean(sl[:, 1]**2)),
                    oracle_mean_m=float(oe.mean()), oracle_mse_m2=float(np.mean(oe**2))))+'\n')
            log.flush(); record['processed_samples'] = len(tokens)
            dump_json(output/'run.json', record)
            print(json.dumps(dict(city=a.city, layout=a.layout, decoded=len(tokens))), flush=True)
    if len(tokens) != source['counts']['validation']:
        raise ValueError('Incomplete selected validation population')
    sl = np.concatenate(local_errors)
    record.update(metrics=dict(gps=error_summary(all_errors), true_target_oracle=error_summary(oracle_errors),
        s_rmse_m=float(np.sqrt(np.mean(sl[:, 0]**2))), l_rmse_m=float(np.sqrt(np.mean(sl[:, 1]**2))),
        standardized_percent_mse=p_squared/points, standardized_dxy_mse=xy_squared/(2*points),
        mean_target_tokens=float(np.mean(tokens)), total_target_tokens=sum(tokens),
        codebook_statistics=encoded['splits']['validation']['summary']['codebook_statistics']),
        decode_and_score_seconds=time.monotonic()-started, per_trip_sha256=sha256(output/'per_trip.jsonl'))
    source['evidence'].recheck()
    record['source_sha256'] = source['evidence'].hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=['chengdu', 'porto'])
    p.add_argument('--layout', required=True, choices=LAYOUTS)
    for name in ['tokenizer', 'manifest', 'cost-run', 'cost-terminal', 'model-terminal', 'encoded', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Explicit empty CUDA_VISIBLE_DEVICES required')
    torch.set_num_threads(1); torch.manual_seed(42)
    git, started, output = revision(), time.monotonic(), owned(a.output)
    with reconstruction_slot():
        output.mkdir(parents=True, exist_ok=False)
        record = dict(experiment_id=output.name, kind='e5_pilot10_native_validation_reconstruction',
            status='running', phase='authenticate_sources', city=a.city, layout=a.layout,
            cpu_lock=NATIVE_RECONSTRUCTION_LOCK,
            seed=42, git_revision=git, device='cpu', threads=1, batch_size=1, split='validation',
            data_fraction=.1, training=False, gps_support='ORACLE true native point counts and full route',
            formal_hypothesis_result=False, actual_budget_matched=False, gpu_hours=0.,
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
            started_utc=datetime.now(timezone.utc).isoformat(),
            source_code_sha256={n:sha256(ROOT/n) for n in sorted(set(code_paths(__file__)+['third_party/htp/stage3_traj_generation.py']))},
            interpretation='Single-seed descriptive rate/distortion; no new gate or threshold. No LLM generation, TEST, SFT release or learned-boundary admission. GPS Haversine radius6371000m by exact trip/native index. s/l: separate projection of reference and prediction onto the SAME reference-matched directed edge in local equirectangular meters; endpoint clamping and curved-edge nearest-projection ambiguity remain. Does not assess predicted route choice.')
        dump_json(output/'run.json', record)
        try:
            execute(a, output, record)
            for n, digest in record['source_code_sha256'].items():
                if sha256(ROOT/n) != digest:raise ValueError('Source changed during evaluation')
            record.update(status='completed', phase='completed')
        except BaseException:
            record.update(status='failed', error=traceback.format_exc()); raise
        finally:
            record.update(elapsed_seconds=time.monotonic()-started, finished_utc=datetime.now(timezone.utc).isoformat())
            dump_json(output/'run.json', record)


if __name__ == '__main__':
    main()
