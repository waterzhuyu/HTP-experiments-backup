"""Build leakage-auditable START teacher inputs on frozen HTP pilot10 routes."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e4_start_pilot10_data'
SEED = 42
TEACHERS = ROOT/'reports/h1_teacher_sources.json'
START_REVISION = '8e5dfca136b63fab402ea43a9a5bf5fffed5074b'
SPECIAL = {'pad': 0, 'mask': 1, 'cls': 2}
ROAD_OFFSET = len(SPECIAL)
CLASS_COLUMNS = {'chengdu': 'road_type', 'porto': 'highway_type'}
TZ = {'chengdu': 'Asia/Shanghai', 'porto': 'Europe/Lisbon'}


def upstream(evidence):
    raw = evidence.record(TEACHERS)
    source, = [r for r in raw['sources'] if r['name'] == 'START']
    path = owned(Path(source['path']))
    git = subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
    if git != START_REVISION or source['revision'] != git:
        raise ValueError('The upstream START teacher source revision differs')
    if subprocess.check_output(['git', '-C', path, 'status', '--porcelain'], text=True).strip():
        raise ValueError('Clean upstream START checkout required')
    for name, digest in source['sha256'].items():
        evidence.check(path/name, digest)
    return dict(name='START', path=str(path), upstream_revision=git, base_weights=None,
                source_files=source['sha256'])


def occurrences(route, mapped, times, number):
    roads = np.asarray(route)
    matched = np.asarray(mapped)
    time_s = np.asarray(times, dtype=float)
    if (roads.ndim != 1 or roads.dtype.kind not in 'iu' or not len(roads)
            or np.any(roads < 0) or np.any(roads >= number) or matched.ndim != 1
            or matched.dtype.kind not in 'iu' or matched.shape != time_s.shape or not len(matched)
            or np.any(matched < 0) or np.any(matched >= len(roads)) or not np.isfinite(time_s).all()
            or np.any(matched[1:] < matched[:-1]) or np.any(np.diff(time_s) < 0.)):
        raise ValueError('Valid monotonic native route/time/point alignment required')
    ordinal = np.arange(len(roads))
    start = np.searchsorted(matched, ordinal, side='left')
    stop = np.searchsorted(matched, ordinal, side='right')
    observed = stop > start
    entry = np.interp(ordinal, ordinal[observed], time_s[start[observed]])
    return (roads.astype(np.int32, copy=False), entry, start.astype(np.int32), stop.astype(np.int32))


def graph_inputs(dataset, city, evidence):
    data = dataset.source['data']
    road_file, edge_file = data/'rn/edge_info.csv', data/'rn/edge_graph.csv'
    evidence.check(road_file, dataset.source['prepared']['source_sha256']['rn/edge_info.csv'])
    evidence.check(edge_file, dataset.source['prepared']['source_sha256']['rn/edge_graph.csv'])
    col = CLASS_COLUMNS[city]
    roads = pd.read_csv(road_file, usecols=[col, 'length', 'bearing'])
    links = pd.read_csv(edge_file, usecols=['from_edge_id', 'to_edge_id'])[['from_edge_id','to_edge_id']].to_numpy()
    n = len(roads)
    if links.shape[1:] != (2,) or links.dtype.kind not in 'iu' or np.any(links < 0) or np.any(links >= n):
        raise ValueError('Static directed road graph uses a foreign ID space')
    x, y = links.T
    direct = np.unique(x.astype(np.int64)*n+y)
    distinct = direct[direct//n != direct%n]
    outgoing = np.bincount(distinct//n, minlength=n)
    incoming = np.bincount(distinct%n, minlength=n)
    street_length = roads.length.to_numpy(dtype=float)
    bearing_deg = roads.bearing.to_numpy(dtype=float)
    bearing_missing = ~np.isfinite(bearing_deg)
    if np.any(street_length < 0) or not np.isfinite(street_length).all() or bearing_missing.all():
        raise ValueError('Static lengths must be valid with at least one measured bearing')
    bearing = np.deg2rad(np.where(bearing_missing, np.nan, bearing_deg))
    names, ids = np.unique(roads[col].fillna('unknown').astype(str), return_inverse=True)
    geom = np.column_stack((np.log1p(street_length), np.sin(bearing), np.cos(bearing),
                            np.log1p(incoming), np.log1p(outgoing)))
    center, scale = np.nanmean(geom, axis=0), np.nanstd(geom, axis=0)
    geom = (geom-center)/np.where(scale > 0, scale, 1.)
    geom[bearing_missing, 1:3] = 0.
    feature = np.column_stack((geom, bearing_missing, np.eye(len(names))[ids]))
    node = np.pad(feature, ((ROAD_OFFSET, 0), (0, 0))).astype(np.float32)
    domain = np.arange(n, dtype=np.int64)
    # Keep the original static arcs and add START-style self loops.
    keys = np.union1d(direct, domain*(n+1)).astype(np.int64)
    special_self = np.arange(ROAD_OFFSET, dtype=np.int64)
    src = np.concatenate((special_self, keys//n+ROAD_OFFSET))
    dst = np.concatenate((special_self, keys%n+ROAD_OFFSET))
    return n, keys, np.stack((src, dst)), node, names, int(bearing_missing.sum())


def transition_indices(road, keys, n):
    requested = road[:-1].astype(np.int64)*n+road[1:]
    ix = np.searchsorted(keys, requested)
    if np.any(ix >= len(keys)) or not np.array_equal(keys[ix],requested):
        raise ValueError('A native route contains a transition outside the static graph')
    return ix


def export_split(dataset, n, keys, out, *, counts=None):
    trips = np.empty(len(dataset), dtype=np.int64)
    ends = np.zeros(len(dataset)+1, dtype=np.int64)
    fields = ('road_ids','entry_seconds','point_start','point_stop')
    parts = {k:[] for k in fields}
    skipped = zero_point = max_points = 0
    for i, item in enumerate(dataset):
        row = item['record']
        road, entry, start, stop = occurrences(row['path'],item['occurrence'],row['time_seq'],n)
        ids = transition_indices(road,keys,n)
        if counts is not None:
            np.add.at(counts,ids,1)
        # Rejecting an illegal source arc applies equally on TRAIN and VAL.
        trips[i] = row['traj_id']
        ends[i+1] = ends[i]+len(road)
        for key,value in zip(fields,(road,entry,start,stop),strict=True):
            parts[key].append(value)
        zero_point += int(np.count_nonzero(start==stop))
        skipped += int(not (stop>start).all())
        max_points = max(max_points,len(row['time_seq']))
    expected = np.load(dataset.manifest/(dataset.base.split+'_traj_ids.npy'),allow_pickle=False)
    if not np.array_equal(trips,expected):
        raise ValueError('Canonical START occurrence export missed a frozen trip')
    with out.open('xb') as f:
        np.savez(f,traj_ids=trips,offsets=ends,**{k:np.concatenate(v) for k,v in parts.items()})
    sizes = np.diff(ends)
    return dict(rows=len(trips),road_occurrences=int(ends[-1]),zero_point_occurrences=zero_point,
                trips_with_zero_point_occurrences=skipped, max_road_occurrences=int(sizes.max()),
                max_raw_points=max_points, length_histogram=dict(Counter(map(int,sizes))))


def execute(a, out, r):
    e = Evidence()
    r['teacher'] = upstream(e)
    train = PilotNativeDataset(a.city,a.manifest,'train')
    pin(e,train.source['evidence'].hashes)
    number, keys, edges, node, classes, missing = graph_inputs(train,a.city,e)
    counts = np.zeros(len(keys),dtype=np.int64)
    r.update(phase='export_train', static_road_count=number, node_feature_dim=node.shape[1], missing_bearing_roads=missing)
    dump_json(out/'run.json',r)
    t = export_split(train,number,keys,out/'train_occurrences.npz',counts=counts)
    del train
    incoming = np.zeros(number,dtype=np.int64)
    np.add.at(incoming,keys%number,counts)
    total = incoming[keys%number]
    p = np.divide(counts,total,out=np.zeros(len(keys),dtype=np.float64),where=total>0)
    probabilities = np.pad(p,(ROAD_OFFSET,0)).astype(np.float32)[:,None]
    with (out/'graph.npz').open('xb') as f:
        np.savez(f,node_features=node,edge_index=edges,loc_trans_prob=probabilities,
                 train_edge_counts=np.pad(counts,(ROAD_OFFSET,0)),road_type_names=np.asarray(classes,dtype=str))
    r['phase'] = 'export_validation_without_fitting'
    dump_json(out/'run.json',r)
    val = PilotNativeDataset(a.city,a.manifest,'validation')
    pin(e,val.source['evidence'].hashes)
    v = export_split(val,number,keys,out/'validation_occurrences.npz')
    if int(counts.sum()) != t['road_occurrences']-t['rows']:
        raise ValueError('TRAIN graph counts differ from each full trajectory transition')
    e.recheck()
    r.update(splits=dict(train=t,validation=v),vocabulary_size=number+ROAD_OFFSET,
             graph_edges=edges.shape[1],train_transition_occurrences=int(counts.sum()),
             train_edges_observed=int(np.count_nonzero(counts)),
             positional_capacity_required=1+max(t['max_road_occurrences'],v['max_road_occurrences']),
             population_manifest_sha256=e.hashes[str(a.manifest/'run.json')],source_sha256=e.hashes.copy(),
             output_sha256={p.name:sha256(p) for p in out.glob('*.npz')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=CLASS_COLUMNS,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('START input preparation is CPU only')
    a.manifest, out = owned(a.manifest), owned(a.output)
    git = revision()
    source_paths = set(code_paths(__file__)) | {str(TEACHERS.relative_to(ROOT))}
    hashes = {name:sha256(ROOT/name) for name in sorted(source_paths)}
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    r = dict(kind=KIND,status='running',phase='bind_sources',city=a.city,git_revision=git,seed=SEED,
             population_manifest=str(a.manifest),policy=POLICY,data_fraction=.1,device='cpu',gpu_hours=0,
             test_dispatch_allowed=False,timezone=TZ[a.city],special_token_ids=SPECIAL,road_token_offset=ROAD_OFFSET,
             source_code_sha256=hashes,splits_requested=SPLITS,metadata_columns=['path','time_seq','traj_id','occurrence'],
             alignment='Earliest monotonic matched E3-c road occurrence; exact native point slices; interpolate empty occurrence time linearly between observed first-point times, clamp ends.',
             graph_statistics='Static class/length/bearing/in-degree/out-degree; missing bearings use mean-standardized zero and an indicator; incoming edge probability based on TRAIN K=1 transition counts; VAL only validated and exported.',
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        execute(a,out,r)
        if any(sha256(ROOT/name)!=digest for name,digest in hashes.items()):
            raise ValueError('START input producer code changed')
        r.update(status='completed',phase='completed')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start)
        dump_json(out/'run.json',r)


if __name__ == '__main__':
    main()
