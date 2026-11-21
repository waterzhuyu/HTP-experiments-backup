"""Prepare fixed-split congestion and abnormal-stop labels for Stage 4."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage3_e3prime_pilot10_prior import TIMEZONES, observations, trip_intervals
from .stage3_e3prime_pilot10_source import load_prior
from .stage3_e5_pilot10_training import code_paths
from .stage4_stop_topology import (ARM_SEPARATION_DEG, JUNCTION_RADIUS_M, STOP_DURATION_S,
                                   STOP_SPEED_MPS, abnormal_stop_features, exclusion_mask,
                                   intersection_endpoints)

TASKS = ('congestion', 'abnormal_stop')
CADENCE = {'chengdu': 10., 'porto': 15.}
CONGESTION_SHARE = .5
DIAGNOSTICS = ('longest_s', 'observed_intervals', 'near_junction_points',
               'excluded_slow_junction_intervals', 'long_gap_intervals', 'zero_time_intervals')


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def protocol(city):
    return dict(congestion=dict(point_low_speed_fraction_of_train_typical=.5, trip_low_speed_time_share=CONGESTION_SHARE,
                               condition='strict greater than for trip label, strict below half typical for interval',
                               weighting='positive incoming elapsed seconds, end observation matched road and local time'),
                abnormal_stop=dict(duration_seconds_strictly_greater_than=STOP_DURATION_S, speed_mps_at_most=STOP_SPEED_MPS,
                                   junction_radius_m=JUNCTION_RADIUS_M, bearing_gap_degrees_strictly_greater_than=ARM_SEPARATION_DEG,
                                   min_distinct_outward_arms=3, maximum_interval_s=2 * CADENCE[city],
                                   resets='zero time, long gap, occurrence transition or either endpoint near an incident intersection'),
                threshold_selection='Fixed physical conventions before inspecting this pilot VAL. VAL is held out for reporting only.',
                source_ontology='Rule-derived proxy labels; no official congestion or parking annotations.',
                unsupported_value=-1, data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False)


def immutable_merge(dest, other):
    for path, digest in other.items():
        if path in dest and dest[path] != digest:
            raise ValueError('Source digest changed: ' + path)
        dest[path] = digest


def make_split(data, prior, ends, near, scale, city, split):
    count = len(data)
    ids = prior['traj_ids']
    if len(ids) != count:
        raise ValueError('Dataset and prior split counts differ')
    y = np.full((count, len(TASKS)), -1, dtype=np.int8)
    diagnostic = np.empty((count, len(DIAGNOSTICS)), dtype=np.float64)
    supported = prior['supported']
    y[supported, 0] = prior['labels'][supported, 1] > CONGESTION_SHARE
    for i, obs in enumerate(observations(data)):
        if obs['traj_id'] != int(ids[i]):
            raise ValueError('Native and prior trip identities/orders differ')
        road, _, dt, speed = trip_intervals(obs, len(ends))
        expected = prior['labels'][i, 2]
        if dt.sum() != expected:
            raise ValueError('Exact positive-time support differs from the prior label')
        point_near = exclusion_mask(np.asarray(obs['geometry']), road, ends, near, scale)
        raw_row = int(data.indices[i])
        base = data.base
        first, last = base.offsets[raw_row:raw_row + 2]
        occurrence = base.occurrence[first:last]
        info = abnormal_stop_features(dt, speed, occurrence, point_near, CADENCE[city])
        y[i, 1] = info['label']
        diagnostic[i] = [info[k] for k in DIAGNOSTICS]
        if (i + 1) % 8192 == 0:
            print(json.dumps(dict(city=city, split=split, trips=i + 1)), flush=True)
    counts = {name: dict(negative=int((ys == 0).sum()), positive=int((ys == 1).sum()),
                         unobservable=int((ys < 0).sum())) for name, ys in zip(TASKS, y.T, strict=True)}
    for c in counts.values():
        c['labeled'] = c['negative'] + c['positive']
        c['positive_fraction'] = c['positive'] / c['labeled'] if c['labeled'] else None
    summary = dict(trips=count, outcomes=counts, longest_nonjunction_stop_s_quantiles=np.quantile(
                        diagnostic[:, 0], [0, .5, .9, .99, 1.]).tolist(),
                   diagnostics_total={name: int(v) for name, v in zip(DIAGNOSTICS[1:], diagnostic[:, 1:].sum(0), strict=True)})
    return dict(traj_ids=ids, labels=y, label_columns=np.asarray(TASKS), stop_diagnostics=diagnostic,
                stop_diagnostic_columns=np.asarray(DIAGNOSTICS), low_speed_time_share=prior['labels'][:, 1]), summary


def execute(a, out, run):
    _, speed_labels, proof, prior_hashes = load_prior(a.prior, city=a.city, sha256=a.prior_sha256, manifest=a.manifest)
    ev = Evidence()
    ev.hashes.update(prior_hashes)
    run.update(prior_source_proof=proof, phase='build_splits', splits={})
    for split in SPLITS:
        dataset = PilotNativeDataset(a.city, a.manifest, split)
        imm = dataset.source['evidence']
        immutable_merge(ev.hashes, imm.hashes)
        if split == 'train':
            source = dataset.source
            road_file = source['data'] / 'rn/edge_info.csv'
            graph_file = source['data'] / 'rn/edge_graph.csv'
            for path in (road_file, graph_file):
                ev.check(path, source['prepared']['source_sha256'][f'rn/{path.name}'])
            roads, graph = pd.read_csv(road_file), pd.read_csv(graph_file)
            mbr = source['cfg']['mbr']
            mid = (mbr['min_lat'] + mbr['max_lat']) / 2
            scale = 6371000. * np.pi / 180 * np.array([np.cos(np.deg2rad(mid)), 1.])
            ends, near, graph_audit = intersection_endpoints(roads.geometry.to_numpy(), graph[
                ['from_edge_id', 'to_edge_id']].to_numpy(), scale)
            run.update(topology=graph_audit, metre_projection=scale.tolist())
            with (out / 'intersection_endpoints.npz').open('xb') as f:
                np.savez(f, road_endpoints_lonlat=ends, road_endpoint_is_intersection=near)
        arrays, summary = make_split(dataset, speed_labels[split], ends, near, scale, a.city, split)
        del dataset
        with (out / f'{split}_labels.npz').open('xb') as f:
            np.savez(f, **arrays)
        run['splits'][split] = summary
        dump_json(out / 'run.json', run)
    ev.recheck()
    run['source_sha256'] = ev.hashes
    run['output_sha256'] = {p.name: sha256(p) for p in out.iterdir() if p.name != 'run.json'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=TIMEZONES)
    for name in ('manifest', 'prior', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--prior-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Label building requires no visible GPU')
    torch.set_num_threads(1)
    git = revision()
    paths = sorted(set(code_paths(__file__)) | {'third_party/htp/stage4_evaluation.py'})
    hashes = {k: sha256(ROOT / k) for k in paths}
    out = owned(a.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    dump_json(out / 'protocol.json', protocol(a.city))
    proto_sha = sha256(out / 'protocol.json')
    run = dict(kind='stage4_pilot10_rhythm_labels', phase='authenticate_prior', status='running', city=a.city,
               population=str(owned(a.manifest)), prior=str(owned(a.prior)), prior_sha256=a.prior_sha256,
               protocol_sha256=proto_sha, git_revision=git, source_code_sha256=hashes, seed=42, gpu_hours=0,
               started_utc=utcnow(), test_dispatch_allowed=False, trainable_steps=0,
               command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', run)
    try:
        execute(a, out, run)
        if sha256(out / 'protocol.json') != proto_sha or any(sha256(ROOT / k) != v for k, v in hashes.items()):
            raise ValueError('Pre-registered source/protocol changed')
        run.update(status='completed', phase='completed')
    except BaseException:
        run.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        run.update(finished_utc=utcnow(), elapsed_seconds=time.monotonic() - started)
        dump_json(out / 'run.json', run)


if __name__ == '__main__':
    main()
