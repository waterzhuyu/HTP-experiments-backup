"""Evaluate shared semantic road factors and exact graph decoding on frozen pilot10 routes."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, load_manifest
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin
from .stage3_e5_pilot10_training import code_paths


LENGTH_CUTS_M = (10, 25, 50, 100, 200, 500)
FACTOR_SIZES = dict(length=7, bearing=9, incoming=5, outgoing=5)


def network(roads, edges):
    size = len(roads)
    if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu'
            or not size or np.any(edges < 0) or np.any(edges >= size)):
        raise ValueError('Exact directed road-ID edges and the static road table required')
    successors = [set() for _ in range(size)]
    predecessors = [set() for _ in range(size)]
    for start, end in edges.tolist():
        successors[start].add(end)
        predecessors[end].add(start)
    length = roads['length'].to_numpy()
    bearing = roads['bearing'].to_numpy()
    if (length.shape != bearing.shape or not np.isfinite(length).all() or np.any(length <= 0)
            or np.isinf(bearing).any() or np.any((bearing[np.isfinite(bearing)] < 0)
                                              | (bearing[np.isfinite(bearing)] > 360))):
        raise ValueError('Road lengths in metres and optional bearings in degrees required')
    bearing_ids = np.full(size, 8, dtype=np.int64)
    known = np.isfinite(bearing)
    bearing_ids[known] = np.floor((bearing[known] + 22.5) / 45).astype(np.int64) % 8
    factors = list(zip(np.searchsorted(LENGTH_CUTS_M, length, side='right').tolist(), bearing_ids.tolist(),
                       [min(len(s), 4) for s in predecessors], [min(len(s), 4) for s in successors], strict=True))
    groups = defaultdict(list)
    for road, factor in enumerate(factors):
        groups[factor].append(road)
    return factors, dict(groups), successors


def decode_factors(sequence, factors, groups, graph, start, end, weights):
    """Same public endpoints in both arms; a graph uses Viterbi, None uses independent IDs."""
    if (not sequence or not 0 <= start < len(factors) or not 0 <= end < len(factors)
            or sequence[0] != factors[start] or sequence[-1] != factors[end]
            or (len(sequence) == 1 and start != end)):
        return None, 0
    if len(sequence) == 1:
        return [start], 1
    if graph is None:
        mid = [groups.get(token, ()) for token in sequence[1:-1]]
        if not all(mid):
            return None, 0
        best = [max(ids, key=lambda road: (weights[road], -road)) for ids in mid]
        return [start, *best, end], 2 if any(len(ids) > 1 for ids in mid) else 1
    current = {start: (float(weights[start]), 1)}
    back = []
    for pos, symbol in enumerate(sequence[1:], 1):
        nxt = {}
        trace = {}
        last = pos + 1 == len(sequence)
        for pred, (value, paths) in current.items():
            for road in sorted(graph[pred]):
                if (last and road != end) or factors[road] != symbol:
                    continue
                score = value + float(weights[road])
                previous_score, previous_paths = nxt.get(road, (-math.inf, 0))
                count = min(2, paths + previous_paths)
                if score > previous_score or (score == previous_score and pred < trace[road]):
                    trace[road] = pred
                    nxt[road] = (score, count)
                else:
                    nxt[road] = (previous_score, count)
        if not nxt:
            return None, 0
        current = nxt
        back.append(trace)
    path = [end]
    for trace in reversed(back):
        path.append(trace[path[-1]])
    return path[::-1], current[end][1]


def legal(route, graph):
    return all(b in graph[a] for a, b in zip(route[:-1], route[1:], strict=True))


def read_routes(raw, selections, road_count):
    file = pq.ParquetFile(raw)
    wanted = {}
    for name, array in selections.items():
        for row, ident in zip(array['raw_rows'].tolist(), array['traj_ids'].tolist(), strict=True):
            if row in wanted:
                raise ValueError('Overlapping canonical TRAIN/VAL physical rows')
            wanted[row] = name, ident
    positions = sorted(wanted)
    if not positions or positions[0] < 0 or positions[-1] >= file.metadata.num_rows:
        raise ValueError('Request outside original trajectory table')
    results = {name: {} for name in selections}
    offset = index = 0
    for block in range(file.num_row_groups):
        end = offset + file.metadata.row_group(block).num_rows
        section = []
        while index < len(positions) and positions[index] < end:
            section.append(positions[index])
            index += 1
        if section:
            frame = file.read_row_group(block, columns=['traj_id', 'cpath'])
            for physical, row in zip(section, frame.take([i - offset for i in section]).to_pylist(), strict=True):
                split, ident = wanted[physical]
                route = row['cpath']
                if (row['traj_id'] != ident or not route or any(type(r) is not int or not 0 <= r < road_count for r in route)):
                    raise ValueError('Selected source row/road IDs differ')
                results[split][ident] = route
        offset = end
    for split, data in selections.items():
        if sorted(results[split]) != data['traj_ids'].tolist():
            raise ValueError('Incomplete canonical road-ID route coverage')
    return results


def trial(route, factors, groups, graph, train_weights, no_prior):
    proposed = dict(raw_road_ids=(route, 1))
    seq = [factors[i] for i in route]
    for name, topology, weights in (
            ('factor_only_train_prior', None, train_weights),
            ('factor_graph_train_prior', graph, train_weights),
            ('factor_graph_no_prior', graph, no_prior)):
        proposed[name] = decode_factors(seq, factors, groups, topology, route[0], route[-1], weights)
    record = {}
    for name, (p, paths) in proposed.items():
        if p is not None and (len(p) != len(route) or p[0] != route[0] or p[-1] != route[-1]):
            raise ValueError('Road-factor reconstruction violated its known endpoints or event count')
        record[name] = dict(decoded=int(p is not None), exact=int(p == route),
                            legal=int(p is not None and legal(p, graph)),
                            position_hits=sum(a == b for a, b in zip(p, route, strict=True)) if p is not None else 0,
                            unique=int(paths == 1), ambiguous=int(paths == 2))
    return record


def execute(a, out, r, e):
    manifest, splits, provenance = load_manifest(a.manifest, a.city)
    pin(e, provenance)
    static = Path(manifest['source_data'])
    e.check(static / 'run.json', manifest['source_sha256'][str(static / 'run.json')])
    prepared = e.record(static / 'run.json')
    local = {k: static / k for k in ('traj.parquet', 'rn/edge_info.csv', 'rn/edge_graph.csv')}
    for k, p in local.items():
        e.check(p, prepared['source_sha256'][k])
    roads = pd.read_csv(local['rn/edge_info.csv'])
    edges = pd.read_csv(local['rn/edge_graph.csv'], usecols=['from_edge_id', 'to_edge_id'])
    factors, groups, graph = network(roads, edges[['from_edge_id', 'to_edge_id']].to_numpy())
    data = read_routes(local['traj.parquet'], splits, len(roads))
    train = Counter(road for route in data['train'].values() for road in route)
    counts = np.asarray([train[i] for i in range(len(roads))], dtype=np.int64)
    train_factors = {factors[i] for i in train}
    weights = np.log1p(counts)
    no_prior = np.zeros_like(weights)
    np.save(out / 'road_factors.npy', np.asarray(factors, dtype=np.int16), allow_pickle=False)
    np.save(out / 'train_road_count.npy', counts, allow_pickle=False)
    ledger = out / 'validation_route_diagnostics.jsonl'
    totals = defaultdict(Counter)
    number = len(data['validation'])
    length = 0
    with ledger.open('x') as stream:
        for i in splits['validation']['traj_ids']:
            route = data['validation'][int(i)]
            result = trial(route, factors, groups, graph, weights, no_prior)
            for name, status in result.items():
                totals[name].update(status)
            length += len(route)
            stream.write(json.dumps(dict(traj_id=int(i), road_occurrences=len(route), **result)) + '\n')
    if any(totals[a]['legal'] != totals[a]['decoded'] for a in ('factor_graph_train_prior','factor_graph_no_prior')):
        raise ValueError('Graph-constrained decoder emitted a non-edge')
    stats = {}
    for name, row in totals.items():
        stats[name] = dict(counts=dict(row), route_coverage=row['decoded'] / number,
                           legal_over_all=row['legal'] / number, exact_route_over_all=row['exact'] / number,
                           correct_occurrences_over_all=row['position_hits'] / length, ambiguity_over_all=row['ambiguous'] / number)
    r.update(train_trips=len(data['train']), validation_trips=number, val_road_occurrences=length,
             train_road_occurrences=int(counts.sum()), train_seen_roads=int(np.count_nonzero(counts)),
             train_unique_factors=len(train_factors),
             val_factor_occurrences_unseen_in_train=sum(factors[i] not in train_factors
                                                       for route in data['validation'].values() for i in route),
             vocabulary=dict(raw_road_symbols=len(roads), fixed_typed_factor_symbols=sum(FACTOR_SIZES.values()),
                             factor_symbols_per_road=4, unique_observed_factor_tuples=len(groups),
                             singleton_roads=sum(len(g) == 1 for g in groups.values()),
                             bearing_missing=sum(f[1] == 8 for f in factors)),
             metrics=stats, source_sha256=e.hashes,
             output_sha256={p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != 'run.json'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=('chengdu', 'porto'))
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Road-factor and graph route audit is CPU only')
    a.manifest, out = owned(a.manifest), owned(a.output)
    e = Evidence()
    e.check(a.manifest / 'run.json', a.manifest_sha256)
    code = {k: sha256(ROOT / k) for k in code_paths(__file__)}
    out.mkdir(parents=True, exist_ok=False)
    r = dict(kind='stage3_e2_pilot10_content_route_audit', city=a.city, status='running',
             data_fraction=.1, seed=42, gpu_hours=0, split='validation', test_dispatch_allowed=False,
             population_policy=POLICY, git_revision=revision(), source_code_sha256=code,
             factor_policy=dict(length_edges_m=LENGTH_CUTS_M, bearing='8 centred 45-degree sectors + unknown',
                                in_out_unique_degree_cap=4, atom_order=list(FACTOR_SIZES),
                                input_road_metadata='Static original length, bearing and directed topology'),
             source_route_field='cpath (complete route road occurrences, not point-aligned opath)',
             decoder='Public origin/destination; maximum sum log(1+selected TRAIN visit count) or no prior; '
                     'exact matching of position factors and graph arcs; count feasible paths up to 2',
             scope='Actual factor bottleneck and directed topology on frozen VAL. Factor sequence from true '
                   'observed route; same-city model route generation and zero-shot model transfer unmeasured.',
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', r)
    try:
        execute(a, out, r, e)
        e.recheck()
        if any(sha256(ROOT / k) != h for k, h in code.items()):
            raise ValueError('Content factor code changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out / 'run.json', r)

if __name__ == '__main__':
    main()
