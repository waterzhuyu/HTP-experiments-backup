"""Compare directed OD route baselines and frozen cross-city factor transfer."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, load_manifest
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin
from .stage3_e2_pilot10_content import FACTOR_SIZES, LENGTH_CUTS_M, legal, network, read_routes
from .stage3_e5_pilot10_training import code_paths


CITIES = ('chengdu', 'porto')
SMOOTHING = 1.
STEP_TIE_COST = 1e-9
ORIGIN_BATCH = 32


def transitions(routes, symbols):
    return Counter((symbols[a], symbols[b]) for route in routes
                   for a, b in zip(route[:-1], route[1:], strict=True))


def cost_matrix(graph, length, symbols=None, counts=None):
    """Normalize smoothed mass only over the outgoing edges of the target road."""
    indptr = [0]
    destinations = []
    weights = []
    for road, successors in enumerate(graph):
        targets = sorted(successors)
        if counts is None:
            costs = length[targets]
        else:
            mass = np.array([counts[symbols[road], symbols[t]] + SMOOTHING for t in targets])
            costs = np.log(mass.sum() / mass) + STEP_TIE_COST if targets else mass
        destinations.extend(targets)
        weights.extend(costs)
        indptr.append(len(destinations))
    size = len(graph)
    return csr_matrix((np.asarray(weights, dtype=np.float64),
                       np.asarray(destinations, dtype=np.int32),
                       np.asarray(indptr, dtype=np.int32)), shape=(size, size))


def predict_routes(matrix, endpoints):
    """This entry point has access only to public start/end road IDs."""
    by_start = defaultdict(set)
    for start, end in endpoints:
        by_start[start].add(end)
    origins = sorted(by_start)
    outputs = {}
    for batch in range(0, len(origins), ORIGIN_BATCH):
        subset = origins[batch:batch + ORIGIN_BATCH]
        dists, predecessors = dijkstra(matrix, directed=True, indices=subset, return_predecessors=True)
        for row, start in enumerate(subset):
            for end in sorted(by_start[start]):
                if not np.isfinite(dists[row, end]):
                    outputs[start, end] = None
                    continue
                route = [end]
                while route[-1] != start:
                    parent = int(predecessors[row, route[-1]])
                    if parent < 0 or len(route) >= matrix.shape[0]:
                        raise ValueError('Invalid predecessor chain for a reachable endpoint')
                    route.append(parent)
                outputs[start, end] = route[::-1]
    if len(outputs) != sum(len(e) for e in by_start.values()):
        raise ValueError('Missing public OD pair')
    return outputs


def multiset_f1(reference, predicted):
    gold, obtained = Counter(reference), Counter(predicted)
    denominator = sum(gold.values()) + sum(obtained.values())
    return 2 * sum((gold & obtained).values()) / denominator if denominator else 1.


def route_scores(reference, predicted, lengths):
    if predicted is None:
        return dict(reached=0, exact=0, road_f1=0., transition_f1=0., hop_mae=None, metres_mae=None)
    return dict(reached=1, exact=int(reference == predicted), road_f1=multiset_f1(reference, predicted),
                transition_f1=multiset_f1(zip(reference[:-1], reference[1:]), zip(predicted[:-1], predicted[1:])),
                hop_mae=abs(len(reference) - len(predicted)),
                metres_mae=abs(float(lengths[reference].sum()) - float(lengths[predicted].sum())))


def city_data(city, a, e):
    path = getattr(a, city + '_manifest')
    e.check(path / 'run.json', getattr(a, city + '_sha256'))
    manifest, splits, provenance = load_manifest(path, city)
    pin(e, provenance)
    static = Path(manifest['source_data'])
    e.check(static / 'run.json', manifest['source_sha256'][str(static / 'run.json')])
    prepared = e.record(static / 'run.json')
    files = {k: static / k for k in ('traj.parquet', 'rn/edge_info.csv', 'rn/edge_graph.csv')}
    for k, p in files.items():
        e.check(p, prepared['source_sha256'][k])
    roads = pd.read_csv(files['rn/edge_info.csv'], usecols=['length', 'bearing'])
    edges = pd.read_csv(files['rn/edge_graph.csv'], usecols=['from_edge_id', 'to_edge_id'])
    factors, _, graph = network(roads, edges[['from_edge_id', 'to_edge_id']].to_numpy())
    data = read_routes(files['traj.parquet'], splits, len(roads))
    if any(not legal(route, graph) for routes in data.values() for route in routes.values()):
        raise ValueError(f'{city}: real routes must use consecutive directed graph edges')
    return dict(factors=factors, graph=graph, lengths=roads['length'].to_numpy(),
                train=data['train'], validation=data['validation'])


def summarize(totals, n):
    reached = totals['reached']
    return dict(validation_trips=n, unreachable=n-reached, reachable_over_all=reached/n,
                legal_over_all=reached/n, exact_over_all=totals['exact']/n, exact_count=totals['exact'],
                road_occurrence_f1=totals['road_f1']/n, directed_transition_f1=totals['transition_f1']/n,
                hop_mae_reached=totals['hop_mae']/reached if reached else None,
                metres_mae_reached=totals['metres_mae']/reached if reached else None)


def evaluate_city(city, info, source_name, source_counts, local_counts, out):
    graph, lengths, factors = info['graph'], info['lengths'], info['factors']
    road_ids = range(len(factors))
    train = info['train'].values()
    arms = {'graph_length_only': (None, None),
            'local_road_id_bigram': (road_ids, transitions(train, road_ids)),
            'local_factor_bigram': (factors, local_counts),
            'source_factor_bigram': (factors, source_counts)}
    gold = info['validation']
    endpoints = {ident: (route[0], route[-1]) for ident, route in gold.items()}
    by_arm = {}
    paths = {}
    for name, (symbols, counts) in arms.items():
        matrix = cost_matrix(graph, lengths, symbols, counts)
        predictions = predict_routes(matrix, endpoints.values())
        totals = Counter()
        distinct_od = Counter()
        for ident, reference in gold.items():
            od = endpoints[ident]
            prediction = predictions[od]
            if prediction is not None and ((prediction[0], prediction[-1]) != od or not legal(prediction, graph)):
                raise ValueError('Target graph, public origin or destination violated')
            metrics = route_scores(reference, prediction, lengths)
            finite = {k: v for k, v in metrics.items() if v is not None}
            totals.update(finite)
            if od[0] != od[1]:
                distinct_od.update(finite)
        n = len(gold)
        n_distinct = sum(start != end for start, end in endpoints.values())
        by_arm[name] = dict(all=summarize(totals, n),
                            distinct_endpoints=summarize(distinct_od, n_distinct) if n_distinct else None)
        paths[name] = predictions
    ledger = out / f'{city}_validation_routes.jsonl'
    with ledger.open('x') as f:
        for ident in sorted(gold):
            start, end = endpoints[ident]
            predictions = {key: path[start, end] for key, path in paths.items()}
            f.write(json.dumps(dict(traj_id=ident, public_od=[start, end], predicted=predictions)) + '\n')
    return dict(train_trips=len(info['train']), validation_trips=len(gold),
                unique_od_pairs=len(set(endpoints.values())), same_origin_destination=len(gold)-n_distinct,
                source_training_city=source_name, road_id_vocabulary=len(factors),
                shared_typed_factor_symbols=sum(FACTOR_SIZES.values()), symbols_per_road=4,
                local_observed_factor_bigrams=len(local_counts), source_observed_factor_bigrams=len(source_counts),
                metrics=by_arm)


def execute(a, out, r, e):
    cities = {city: city_data(city, a, e) for city in CITIES}
    factors = {city: transitions(info['train'].values(), info['factors']) for city, info in cities.items()}
    for city, counts in factors.items():
        rows = [{'a': a, 'b': b, 'count': n} for (a, b), n in sorted(counts.items())]
        dump_json(out / f'{city}_train_factor_bigrams.json', rows)
    cities_report = {}
    for city, other in (CITIES, CITIES[::-1]):
        cities_report[city] = evaluate_city(city, cities[city], other, factors[other], factors[city], out)
    r.update(cities=cities_report, source_sha256=e.hashes,
             output_sha256={p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != 'run.json'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for c in CITIES:
        p.add_argument(f'--{c}-manifest', required=True, type=Path)
        p.add_argument(f'--{c}-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('OD route baseline is CPU only')
    for city in CITIES:
        field = city + '_manifest'
        setattr(a, field, owned(getattr(a, field)))
    out = owned(a.output)
    e = Evidence()
    code_paths_used = set(code_paths(__file__)) | {'src/htp_reproduction/stage3_e2_pilot10_content.py'}
    code = {k: sha256(ROOT / k) for k in code_paths_used}
    out.mkdir(parents=True, exist_ok=False)
    r = dict(status='running', kind='stage3_e2_pilot10_od_routes', data_fraction=.1, seed=42, gpu_hours=0,
             split='validation', population_policy=POLICY, test_dispatch_allowed=False,
             scope='Count-based directed OD route generation, no Qwen, no GPS, no true interior input',
             target_city_input_zero_shot='Static road graph, static road factors and the public OD per request. '
                                         'Only opposite-city selected TRAIN contributes transition counts.',
             decoder='Directed Dijkstra; smoothed local outgoing negative log likelihood + epsilon per edge. '
                     'Graph-only control minimizes summed destination road metres. Same-road OD returns one road.',
             condition='Origin and destination road IDs only; no true route length or intermediate factor sequence',
             factor_length_cuts_m=LENGTH_CUTS_M, factor_sizes=FACTOR_SIZES, smoothing=SMOOTHING,
             step_tie_cost=STEP_TIE_COST, scipy_version=scipy.__version__, source_code_sha256=code,
             started_utc=datetime.now(timezone.utc).isoformat(), git_revision=revision(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', r)
    try:
        execute(a, out, r, e)
        e.recheck()
        if any(sha256(ROOT / k) != h for k, h in code.items()):
            raise ValueError('Route generation code changed during the run')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
