"""Evaluate an exact TRAIN-only last-road frequency baseline and adjacency control."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import SPLITS
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_next_road import next_road_accuracy


def predict(train_last, train_y, val_last, adjacency):
    """Order by TRAIN conditional count, TRAIN global count and stable road ID."""
    global_count = Counter(int(y) for y in train_y if y >= 0)
    by_road = defaultdict(Counter)
    for road, label in zip(train_last, train_y, strict=True):
        if road >= 0 and label >= 0:
            by_road[int(road)][int(label)] += 1
    if not global_count:
        raise ValueError('TRAIN has no observed next-road labels')
    total_order = sorted(range(len(adjacency)), key=lambda x: (-global_count[x], x))
    unrestricted = np.full((len(val_last),5), -1, dtype=np.int32)
    restricted = unrestricted.copy()
    for road in np.unique(val_last):
        mask = val_last == road
        local = by_road[road]
        order = lambda x: (-local[x], -global_count[x], x)
        local_ranked = sorted(local, key=order)[:5]
        local_candidates = set(local_ranked)
        backoff = [c for c in total_order[:10] if c not in local_candidates]
        overall = (local_ranked + backoff)[:5]
        candidates = overall if road < 0 else sorted(adjacency[road], key=order)[:5]
        unrestricted[mask, :len(overall)] = overall
        restricted[mask, :len(candidates)] = candidates
    return unrestricted, restricted


def load_inputs(a, evidence):
    artifact, receipt = owned(a.run), owned(a.verification)
    p = evidence.record(receipt)
    if (p.get('status') != 'passed' or p.get('verification_kind') != 'next_road'
            or p.get('source_run') != str(artifact) or p.get('seed') != 42
            or evidence.hashes[str(receipt)] != a.verification_sha256):
        raise ValueError('Next-road label and independent prefix verification required')
    evidence.check(artifact/'run.json', p['source_run_sha256'])
    r = json.loads((artifact/'run.json').read_text())
    city, n = r['city'], r['num_roads']
    receipts = p['source_sha256']
    manifest = Path(r['population_manifest']) / 'run.json'
    evidence.check(manifest, receipts[str(manifest)])
    m = json.loads(manifest.read_text())
    graph = (Path(m['source_data']) / 'rn/edge_graph.csv').resolve()
    evidence.check(graph, receipts[str(graph)])
    arcs = pd.read_csv(graph, usecols=['from_edge_id','to_edge_id'])[['from_edge_id','to_edge_id']].to_numpy()
    adjacent = [set() for _ in range(n)]
    for x, y in arcs:
        adjacent[x].add(y)
    folder = ROOT / 'artifacts/stage2_encoded' / f'stage2_{city}_e3a_pilot10_prefix80_encoding_seed42_attempt1'
    evidence.check(folder/'run.json', receipts[str(folder/'run.json')])
    prefix = json.loads((folder/'run.json').read_text())
    roles = {}
    for split in SPLITS:
        file = artifact / f'{split}_labels.npz'
        evidence.check(file, receipts[str(file)])
        with np.load(file, allow_pickle=False) as data:
            labels = {k: data[k] for k in ('traj_ids','selected_input_sha256','road_ids')}
        ids, hashes = labels['traj_ids'], labels['selected_input_sha256']
        last_roads = np.full(len(ids), -1, dtype=np.int32)
        offset = 0
        for i in range(len(prefix['splits'][split]['chunks'])):
            file = folder / split / f'chunk_{i:06d}.jsonl'
            evidence.check(file, receipts[str(file)])
            for raw in file.read_text().splitlines():
                row = json.loads(raw)
                if (offset >= len(ids) or row['traj_id'] != ids[offset]
                        or row['selected_input_sha256'].encode('ascii') != hashes[offset]):
                    raise ValueError('Leakage-safe prefix identity differs')
                if row['status'] == 'encoded':
                    last_roads[offset] = row['route'][-1]
                    if not 0 <= last_roads[offset] < n:
                        raise ValueError('Unknown final prefix road')
                elif row['status'] != 'missing_match_input' or row['route'] is not None:
                    raise ValueError('Prefix state differs')
                offset += 1
        if offset != len(ids):
            raise ValueError('Incomplete prefix rows')
        roles[split] = last_roads, labels
    return city, adjacent, roles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('run','verification','output'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--verification-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Baseline uses no GPU')
    git, out = revision(), owned(a.output)
    code = {k: sha256(ROOT/k) for k in code_paths(__file__)}
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    r = dict(kind='stage4_pilot10_next_road_frequency_baseline', status='running',
        seed=42, git_revision=git, gpu_hours=0, source_code_sha256=code,
        seed_usage='Fixed selected population only; count fitting is deterministic',
        policy='Fit only labeled TRAIN rows; predict all VAL rows with observed prefix roads or a global fallback.',
        tie_break='Local frequency, global frequency, road ID. Restrict to graph successors only in the separate adjacency arm.',
        test_dispatch_allowed=False, started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        evidence = Evidence()
        city, adj, roles = load_inputs(a, evidence)
        tr, y = roles['train']
        va, truth = roles['validation']
        unrestricted, restricted = predict(tr, y['road_ids'], va, adj)
        scores = {}
        for tag, ranked in [('unrestricted',unrestricted),('adjacency',restricted)]:
            scores[tag] = next_road_accuracy(truth, truth['traj_ids'], truth['selected_input_sha256'], ranked, len(adj), va < 0)
        with (out/'validation_ranked.npz').open('xb') as f:
            np.savez(f, traj_ids=truth['traj_ids'], unrestricted=unrestricted, adjacency=restricted)
        evidence.recheck()
        if any(sha256(ROOT/k) != v for k, v in code.items()):
            raise ValueError('Baseline source changed')
        r.update(status='completed', city=city, source_sha256=evidence.hashes, validation=scores,
            train_requested=len(tr), train_with_label=int(np.count_nonzero(y['road_ids']>=0)),
            output_sha256={'validation_ranked.npz':sha256(out/'validation_ranked.npz')})
        print(json.dumps(dict(city=city,scores=scores)),flush=True)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        dump_json(out/'run.json',r)


if __name__ == '__main__':
    main()
