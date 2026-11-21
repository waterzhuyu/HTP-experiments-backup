"""Build independent next-road targets for the exact independently matched 80% prefix."""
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
from .h1_views import make_gps_view
from .stage234_pilot10 import POLICY, SPLITS, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths

MISSING = -1


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def following_road(path, occurrences, n_prefix):
    path, occurrence = np.asarray(path), np.asarray(occurrences)
    if (path.ndim != 1 or not len(path) or path.dtype.kind not in 'iu'
            or np.any(path < 0) or occurrence.ndim != 1 or occurrence.dtype.kind not in 'iu'
            or not 1 <= n_prefix < len(occurrence) or np.any(occurrence < 0)
            or np.any(occurrence >= len(path)) or np.any(np.diff(occurrence.astype(np.int64)) < 0)):
        raise ValueError('Exact nonempty prefix and monotone native road occurrences required')
    current = int(occurrence[n_prefix - 1])
    if current == occurrence[-1]:
        return int(path[current]), MISSING
    return int(path[current]), int(path[current + 1])


def build_split(dataset, adjacent, city, split):
    count = len(dataset)
    ids = np.empty(count, dtype=np.int64)
    digest = np.empty(count, dtype='S64')
    road = np.empty(count, dtype=np.int32)
    in_graph = np.zeros(count, dtype=bool)
    for i in range(count):
        item = dataset[i]
        r = item['record']
        view = make_gps_view(int(r['traj_id']), r['gps_seq'], r['time_seq'], view='prefix80')
        current, label = following_road(r['path'], item['occurrence'], len(view.native_indices))
        if current >= len(adjacent) or label >= len(adjacent):
            raise ValueError('Reference occurrence outside the original dense road inventory')
        ids[i], digest[i], road[i] = view.traj_id, view.input_sha256.encode('ascii'), label
        in_graph[i] = label != MISSING and label in adjacent[current]
        if (i + 1) % 8192 == 0:
            print(json.dumps(dict(city=city, split=split, trips=i + 1)), flush=True)
    if len(set(ids.tolist())) != count:
        raise ValueError('Repeated target IDs')
    has_target = road != MISSING
    summary = dict(trips=count, with_reference_road=int(has_target.sum()), no_later_road=int((~has_target).sum()),
                   native_transition_in_graph=int(in_graph.sum()),
                   native_transition_outside_graph=int(np.count_nonzero(has_target & ~in_graph)))
    return dict(traj_ids=ids, selected_input_sha256=digest, road_ids=road, reference_transition_in_graph=in_graph), summary


def next_road_accuracy(targets, predicted_ids, predicted_hashes, ranked_roads, num_roads, prefix_match_missing):
    """The target side supplies identity and next-road labels only; zero count is explicit."""
    predicted_ids = np.asarray(predicted_ids)
    predicted_hashes = np.asarray(predicted_hashes)
    ranks = np.asarray(ranked_roads)
    missing = np.asarray(prefix_match_missing)
    truth = np.asarray(targets['road_ids'])
    if (not np.array_equal(predicted_ids, targets['traj_ids'])
            or not np.array_equal(predicted_hashes, targets['selected_input_sha256'])
            or ranks.shape != (len(truth), 5) or ranks.dtype.kind not in 'iu'
            or np.any(ranks < -1) or np.any(ranks >= num_roads)
            or np.any((ranks[:, :-1] == -1) & (ranks[:, 1:] != -1))
            or truth.ndim != 1 or np.any(truth < -1) or np.any(truth >= num_roads)
            or missing.shape != truth.shape or missing.dtype != np.bool_):
        raise ValueError('Exact prefix IDs, fingerprints, and right-padded top-five ranks required')
    for col in range(1, 5):
        repeated = (ranks[:, col] >= 0) & np.any(ranks[:, :col] == ranks[:, col, None], axis=1)
        if repeated.any():
            raise ValueError('Repeated ranked candidate')
    valid = truth != MISSING
    matches = valid[:, None] & (ranks == truth[:, None])
    def stats(rows):
        n = int(rows.sum())
        return dict(trips=n, acc_at_1=float(matches[rows, 0].mean()) if n else None,
                    acc_at_5=float(matches[rows].any(1).mean()) if n else None)
    return dict(requested_trips=len(truth), has_next_road=stats(valid), no_later_road=int((~valid).sum()),
                missing_prefix_match=stats(valid & missing), matched_prefix=stats(valid & ~missing),
                model_predictions_without_candidate=int(np.count_nonzero(valid & (ranks[:, 0] < 0))))


def execute(args, out, r):
    evidence = Evidence()
    for split in SPLITS:
        data = PilotNativeDataset(args.city, args.manifest, split)
        source = data.source
        for name, digest in source['evidence'].hashes.items():
            if name in evidence.hashes and evidence.hashes[name] != digest:
                raise ValueError('Train/VAL data source differs: ' + name)
            evidence.hashes[name] = digest
        if split == 'train':
            n_roads = source['cfg']['num_roads']
            csv = source['data'] / 'rn/edge_graph.csv'
            evidence.check(csv, source['prepared']['source_sha256']['rn/edge_graph.csv'])
            arcs = pd.read_csv(csv, usecols=['from_edge_id', 'to_edge_id'])[['from_edge_id', 'to_edge_id']].to_numpy()
            if arcs.dtype.kind not in 'iu' or np.any(arcs < 0) or np.any(arcs >= n_roads):
                raise ValueError('Road graph indices exceed the static vocabulary')
            adjacent = [set() for _ in range(n_roads)]
            for a, b in arcs:
                adjacent[a].add(b)
            r.update(phase='build_labels', num_roads=n_roads, directed_arcs=len(arcs))
        values, summary = build_split(data, adjacent, args.city, split)
        del data
        with (out / (split + '_labels.npz')).open('xb') as f:
            np.savez(f, **values)
        r['splits'][split] = summary
        dump_json(out / 'run.json', r)
    evidence.recheck()
    r['source_sha256'] = evidence.hashes
    r['output_sha256'] = {s + '_labels.npz': sha256(out / (s + '_labels.npz')) for s in SPLITS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=('chengdu', 'porto'))
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU-only target construction requires empty CUDA visibility')
    torch.set_num_threads(1)
    git, out = revision(), owned(a.output)
    source = {path: sha256(ROOT / path) for path in code_paths(__file__)}
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    r = dict(kind='stage4_pilot10_next_road_targets', city=a.city, status='running', phase='authenticate',
        population_manifest=str(owned(a.manifest)), population_policy=POLICY, data_fraction=.1,
        scope='Target-only full native route. Model input comes from independently matched prefix GPS.',
        prefix='Original prefix80 GPSView implementation, indices [0:floor(4N/5)], identical input fingerprint',
        next_road='First next traversed native route occurrence after the last prefix observation. Retain empty intermediate roads. No later observed occurrence uses target -1.',
        test_dispatch_allowed=False, seed=42, gpu_hours=0, git_revision=git, source_code_sha256=source,
        started_utc=utcnow(), splits={}, command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', r)
    try:
        execute(a, out, r)
        if any(sha256(ROOT / path) != sha for path, sha in source.items()):
            raise ValueError('Source changed during independent target build')
        r.update(status='completed', phase='completed')
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=utcnow(), elapsed_seconds=time.monotonic() - started)
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
