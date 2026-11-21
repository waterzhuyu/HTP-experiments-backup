"""Build origin, destination and departure conditions without retaining a full route."""
import argparse
from datetime import datetime, timezone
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
from .stage3_e3prime_pilot10_prior import TIMEZONES
from .stage3_e5_pilot10_training import code_paths

OD_FIELDS = ('traj_ids', 'origin_road', 'destination_road', 'local_second', 'weekend')


def departure_clock(epoch, city):
    t = np.asarray(epoch, dtype=np.float64)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(t != np.floor(t)):
        raise ValueError('Integer Unix departure time required')
    date = pd.to_datetime(t, unit='s', utc=True).tz_convert(TIMEZONES[city])
    return np.asarray(date.hour * 3600 + date.minute * 60 + date.second, dtype=np.int32), np.asarray(date.weekday >= 5)


def build_split(dataset, city, graph):
    ids, left, right, depart = [], [], [], []
    illegal = 0
    for r in dataset.records:
        route = np.asarray(r['path'])
        if (route.ndim != 1 or not len(route) or route.dtype.kind not in 'iu'
                or np.any(route < 0) or np.any(route >= len(graph))):
            raise ValueError('Invalid native reference road IDs')
        ids.append(int(r['traj_id']))
        left.append(int(route[0]))
        right.append(int(route[-1]))
        depart.append(r['time_seq'][0])
        illegal += not all(int(y) in graph[int(x)] for x, y in zip(route[:-1], route[1:], strict=True))
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) != len(dataset) or len(np.unique(ids)) != len(ids):
        raise ValueError('Incomplete or repeated selected OD condition rows')
    clock, weekends = departure_clock(depart, city)
    a, b = np.asarray(left, dtype=np.int32), np.asarray(right, dtype=np.int32)
    return dict(zip(OD_FIELDS, (ids, a, b, clock, weekends), strict=True)), dict(
        trips=len(ids), same_road_endpoints=int(np.count_nonzero(a == b)),
        nonadjacent_native_route_count=illegal, distinct_condition_tuples=len(np.unique(
            np.stack((a,b,clock,weekends), axis=1),axis=0)))


def execute(a, root, r):
    evidence = Evidence()
    for split in SPLITS:
        dataset = PilotNativeDataset(a.city, a.manifest, split)
        for path, digest in dataset.source['evidence'].hashes.items():
            old = evidence.hashes.get(path)
            if old is not None and old != digest:
                raise ValueError('Split source changed: ' + path)
            evidence.hashes[path] = digest
        if split == 'train':
            p = dataset.source['data'] / 'rn/edge_graph.csv'
            evidence.check(p, dataset.source['prepared']['source_sha256']['rn/edge_graph.csv'])
            arcs = pd.read_csv(p, usecols=['from_edge_id','to_edge_id'])[['from_edge_id','to_edge_id']].to_numpy()
            size = dataset.source['cfg']['num_roads']
            if arcs.dtype.kind not in 'iu' or np.any(arcs < 0) or np.any(arcs >= size):
                raise ValueError('Unknown nodes in directed static road graph')
            graph = [set() for _ in range(size)]
            for x,y in arcs:
                graph[x].add(y)
            r.update(phase='extract_conditions', num_roads=size)
            dump_json(root/'run.json',r)
        arrays, summary = build_split(dataset, a.city, graph)
        del dataset
        with (root/(split+'_conditions.npz')).open('xb') as f:
            np.savez(f, **arrays)
        r['splits'][split] = summary
        dump_json(root/'run.json',r)
    evidence.recheck()
    r.update(source_sha256=evidence.hashes,
        output_sha256={s+'_conditions.npz':sha256(root/(s+'_conditions.npz')) for s in SPLITS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=TIMEZONES, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU-only condition extraction')
    torch.set_num_threads(1)
    git, root = revision(), owned(a.output)
    code = {n:sha256(ROOT/n) for n in code_paths(__file__)}
    root.mkdir(parents=True, exist_ok=False)
    start=time.monotonic()
    r=dict(kind='stage4_pilot10_origin_destination_conditions', city=a.city, status='running', phase='authenticate',
        seed=42, data_fraction=.1, population_policy=POLICY, population_manifest=str(owned(a.manifest)),
        git_revision=git, source_code_sha256=code, started_utc=datetime.now(timezone.utc).isoformat(),
        gpu_hours=0, splits={}, test_dispatch_allowed=False, formal_hypothesis_result=False,
        endpoint_definition='First and last original map-matched route edges, not precise GPS coordinate prompts',
        clock_definition='Only first observed timestamp translated to local HH:MM:SS and weekday/weekend',
        feature_columns=list(OD_FIELDS),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(root/'run.json',r)
    try:
        execute(a,root,r)
        if any(sha256(ROOT/k)!=v for k,v in code.items()):
            raise ValueError('OD condition implementation changed')
        r.update(status='completed', phase='completed')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start)
        dump_json(root/'run.json',r)


if __name__ == '__main__':
    main()
