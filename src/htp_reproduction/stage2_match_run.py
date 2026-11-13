"""CPU matching engineering check and complete frozen-prefix preparation.

No training, labels, full-trip matched routes, row-limit option, or GPU use.
Every attempt has its own immutable directory; failures are kept explicitly.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import yaml

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import SPLITS, verified_rq_source
from .h1_view_sources import _view_batches
from .h1_views import make_gps_view
from .stage2_matching import (
    FMM_SOURCE, IMAGE_ID, LocalFrame, MatchConfig, build_network, load_network,
    match_selected_views,
)


SOURCES = ['src/htp_reproduction/' + name + '.py' for name in
           ['stage2_matching','stage2_match_run','h1_sources','h1_view_sources','h1_views','common']]+['uv.lock']


def now(): return datetime.now(timezone.utc).isoformat()


def engineering(output, record):
    """Synthetic behaviour checks + every static road in both cities, no GPS."""
    frame = LocalFrame(0.,0.)
    # Directed line then a disconnected line; no invented reciprocal edges.
    lines = [[[0.,0.],[100.,0.]], [[100.,0.],[200.,0.]], [[1000.,0.],[1100.,0.]]]
    inputs = output/'synthetic_inputs'; inputs.mkdir()
    wkts = ['LINESTRING ('+','.join(f'{x:.17g} {y:.17g}' for x,y in frame.inverse(line))+')' for line in lines]
    pd.DataFrame({'geometry':wkts}).to_csv(inputs/'roads.csv',index=False)
    pd.DataFrame({'from_edge_id':[0], 'to_edge_id':[1]}).to_csv(inputs/'graph.csv',index=False)
    build_network(inputs/'roads.csv', inputs/'graph.csv',
        dict(min_lon=-.1,max_lon=.1,min_lat=-.1,max_lat=.1), output/'synthetic_network')
    network = load_network(output/'synthetic_network')
    def view(i, points, times):
        return make_gps_view(i, frame.inverse(points), times, view='prefix80')
    views = [
        view(11, [[10.,1.],[50.,2.],[120.,1.],[160.,2.],[190.,0.]], [0,5,10,15,20]),
        view(12, [[10.,2000.],[50.,2000.],[80.,2000.]], [0,5,10]),
        view(13, [[30.,1.],[50.,0.]], [0,5]),
        view(14, [[20.,1.],[1030.,1.],[1070.,1.]], [0,60,120]),
    ]
    results = match_selected_views(views, network, output/'synthetic_matches')
    expected = ['matched','unmatched_no_candidate','matched','unmatched_disconnected']
    if [r['status'] for r in results] != expected:
        raise ValueError('Synthetic status differs: '+str([r['status'] for r in results]))
    if results[0]['cpath'] != [0,1] or results[0]['occurrence'] != [0,0,1,1]:
        raise ValueError('Synthetic directed route occurrence mismatch')
    if results[2]['selected_points'] != 1 or results[2]['occurrence'] != [0]:
        raise ValueError('Singleton prefix not retained exactly')
    # Same native length, different held-out last point/time: identical CLI input/results.
    changed = view(11, [[10.,1.],[50.,2.],[120.,1.],[160.,2.],[3000.,3000.]], [0,5,10,15,20000])
    again = match_selected_views([changed]+views[1:], network, output/'synthetic_suffix_changed')
    if results != again or sha256(output/'synthetic_matches/input.csv') != sha256(output/'synthetic_suffix_changed/input.csv'):
        raise ValueError('Held-out suffix influenced matching')
    record['synthetic'] = dict(statuses=expected, singleton=True, suffix_invariant=True,
        exact_occurrence=True, failed_id_zero_recovered=results[1]['engine_id_recovered_by_order'])
    record['networks'] = {}
    for city in ['chengdu','porto']:
        data = ROOT/'artifacts/data_v2'/city
        prepared = json.loads((data/'run.json').read_text())
        cfg = yaml.safe_load((ROOT/f'artifacts/runs/{city}/htp_{city}_full_seed42/stage1_config.yaml').read_text())
        for name in ['rn/edge_info.csv','rn/edge_graph.csv']:
            if sha256(data/name) != prepared['source_sha256'][name]:
                raise ValueError('Prepared static road source changed')
        report = build_network(data/'rn/edge_info.csv',data/'rn/edge_graph.csv',cfg['mbr'], output/city)
        record['networks'][city] = dict(path=str(output/city), **report)
        dump_json(output/'run.json', record)


def full_prefix(output, record, city, network_path):
    source = verified_rq_source(ROOT/f'artifacts/corpus/htp_{city}_full_corpus_seed42')
    network = load_network(network_path)
    if network['record']['mbr'] != source['cfg']['mbr']:
        raise ValueError('Static matching frame differs from fixed city MBR')
    for name in ['rn/edge_info.csv','rn/edge_graph.csv']:
        path = source['data']/name
        source['evidence'].check(path, source['prepared']['source_sha256'][name])
        if network['record']['source_sha256'].get(str(path.resolve())) != sha256(path):
            raise ValueError('Static network uses different city source')
    record.update(city=city, view='prefix80', batch_size=2048, counts=source['counts'],
        network_path=str(network['path']), network_manifest_sha256=sha256(network['path']/'run.json'),
        source_sha256=source['evidence'].hashes, splits={},
        failure_policy='Keep every failed trip ID in denominator; no fallback to full-trip route or silent filtering',
        selected_input='raw geometry/time only, retain indices [0:floor(4*N/5)], no interpolation or forced endpoint',
        parameters=vars(MatchConfig()),
        limitation='Preprocessing only; unmatched policy for model inputs remains to be preregistered; no tokenizer encode, GPS decode, destination labels or H2 task metrics')
    dump_json(output/'run.json', record)
    for split in SPLITS:
        expected = source['ids'][split]; seen = np.zeros(len(expected),dtype=bool)
        counts = Counter(); chunks = []; point_count = 0; error_sum = 0.; max_error = 0.
        split_dir = output/split; split_dir.mkdir()
        for index, views in enumerate(_view_batches(source, split, 'prefix80', 2048)):
            directory = split_dir/f'chunk_{index:06d}'
            results = match_selected_views(views, network, directory)
            for view, result in zip(views, results, strict=True):
                position = int(np.searchsorted(expected, result['traj_id']))
                if position == len(expected) or expected[position] != view.traj_id or seen[position]:
                    raise ValueError('Repeated/out-of-split matching result')
                seen[position] = True; counts[result['status']] += 1
                if result['status'] == 'matched':
                    point_count += len(result['error_m']); error_sum += sum(result['error_m'])
                    max_error = max(max_error,max(result['error_m']))
            chunks.append(dict(path=str(directory), rows=len(results), manifest_sha256=sha256(directory/'run.json')))
            record['splits'][split] = dict(status='running', samples=int(seen.sum()), expected=len(expected),
                statuses=dict(counts), matched_points=point_count, mean_matching_error_m=error_sum/point_count if point_count else None,
                max_matching_error_m=max_error if point_count else None, chunks=chunks)
            record.update(checked_utc=now(), elapsed_seconds=time.monotonic()-record['_start'])
            dump_json(output/'run.json', record)
        if not seen.all(): raise ValueError('Incomplete frozen prefix population')
        record['splits'][split]['status'] = 'completed'
        record['splits'][split]['unique_full_coverage'] = True
        dump_json(output/'run.json', record)
    source['evidence'].recheck()
    load_network(network_path)  # Re-authenticate all static files after consuming GPS.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['engineering','full-prefix'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--city',choices=['chengdu','porto'])
    parser.add_argument('--network',type=Path)
    args = parser.parse_args()
    if (args.mode == 'full-prefix') != (args.city is not None and args.network is not None):
        parser.error('full-prefix requires --city and --network; engineering takes neither')
    git = revision(); output = args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    record = dict(experiment_id=output.name,kind='stage2_matching_'+args.mode,status='running',git_revision=git,
        seed=42,device='cpu',gpu_hours=0, pid=os.getpid(),started_utc=now(),_start=time.monotonic(),
        fmm_source=FMM_SOURCE,image_id=IMAGE_ID,source_code_sha256={p:sha256(ROOT/p) for p in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_match_run',
            '--mode',args.mode,'--output',str(output)]+(['--city',args.city,'--network',str(args.network.resolve())] if args.city else []))
    dump_json(output/'run.json', record)
    try:
        if args.mode == 'engineering': engineering(output,record)
        else: full_prefix(output,record,args.city,args.network)
        for name, expected in record['source_code_sha256'].items():
            if sha256(ROOT/name) != expected: raise ValueError('Source code changed during matching: '+name)
        record['status'] = 'completed'
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=now(),elapsed_seconds=time.monotonic()-record.pop('_start'))
        dump_json(output/'run.json',record)


if __name__ == '__main__': main()
