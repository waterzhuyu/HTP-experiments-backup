"""Immutable 10% whole-trip manifests shared by all Stage2/3/4 experiments.

This is an exploration population, never a full-data result. No TEST dispatch.
Only selected TRAIN records fit normalization. Existing matching is data reuse,
not permission to reuse full-trained tokenizer weights in a pilot comparison.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import shlex
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import CITY_COUNTS

POLICY = 'stage234_pilot10_seed42_v1'
SPLITS = ('train', 'validation')
SOURCE_FILES = ['src/htp_reproduction/stage234_pilot10.py',
                'src/htp_reproduction/common.py', 'uv.lock']


def select_positions(ids, city, split):
    ids = np.asarray(ids)
    if (city not in CITY_COUNTS or split not in SPLITS or ids.ndim != 1
            or ids.dtype.kind not in 'iu' or len(ids) < 10 or np.any(ids < 0)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError('Unique whole-trip IDs in explicit TRAIN/VAL required')
    # Stable across source row ordering, platforms and numpy RNG versions.
    ranked = sorted(range(len(ids)), key=lambda i: (
        hashlib.sha256(f'{POLICY}|{city}|{split}|{int(ids[i])}'.encode()).digest(), int(ids[i])))
    chosen = ranked[:len(ids)//10]
    return np.array(sorted(chosen, key=lambda i: int(ids[i])), dtype=np.int64)


def fit_normalization(records):
    xy = np.concatenate([np.asarray(r['dxy'], dtype=np.float64) for r in records])
    progress = np.concatenate([np.asarray(r['percent_dist'], dtype=np.float64) for r in records])
    if xy.shape != (len(progress), 2) or not np.isfinite(xy).all() or not np.isfinite(progress).all():
        raise ValueError('Invalid selected TRAIN targets')
    z = dict(mean_dx=float(xy[:,0].mean()), mean_dy=float(xy[:,1].mean()),
        std_dx=float(xy[:,0].std()), std_dy=float(xy[:,1].std()),
        mean_percent_dist=float(progress.mean()), std_percent_dist=float(progress.std()))
    if min(z[k] for k in ['std_dx','std_dy','std_percent_dist']) <= 0:
        raise ValueError('Degenerate selected TRAIN normalization')
    return z


def _owned(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT/'artifacts'):
        raise ValueError('Pilot artifacts must remain in remote workspace artifacts')
    return path


def build(city, output):
    rev = revision(); started = time.monotonic(); output = _owned(output)
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT/'artifacts/data_v2'/city
    r = dict(experiment_id=output.name, kind='stage234_pilot10_population', status='running',
        policy=POLICY, city=city, seed=42, fraction=0.1, rounding='floor(N/10)',
        test_dispatch_allowed=False, full_dispatch_allowed=False, formal_hypothesis_result=False,
        source_data=str(data), git_revision=rev, started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCE_FILES}, source_sha256={}, output_sha256={})
    dump_json(output/'run.json',r)
    try:
        prep = json.loads((data/'run.json').read_text())
        if prep.get('status') != 'completed' or prep.get('counts') != CITY_COUNTS[city]:
            raise ValueError('Full frozen parent partition required')
        for path,expected in [(data/'run.json',None), (data/'traj.parquet',prep['source_sha256']['traj.parquet'])]:
            digest=sha256(path)
            if expected and digest != expected: raise ValueError('Parent source changed')
            r['source_sha256'][str(path)] = digest
        raw = pd.read_parquet(data/'traj.parquet',columns=['traj_id','user_id'])
        ids = raw.traj_id.to_numpy(); populations = {}; r['splits'] = {}
        if len(np.unique(ids)) != len(ids): raise ValueError('Duplicate parent IDs')
        for split in SPLITS:
            ip=data/f'{split}_index.npy'; digest=sha256(ip)
            if digest != prep['output_sha256'][ip.name]: raise ValueError('Parent split changed')
            r['source_sha256'][str(ip)]=digest; index=np.load(ip,allow_pickle=False)
            if len(index)!=CITY_COUNTS[city][split]: raise ValueError('Parent population count changed')
            pos=select_positions(ids[index],city,split); selected=index[pos]
            populations[split]=selected
            for name,array in [(f'{split}_positions.npy',pos),(f'{split}_raw_rows.npy',selected),(f'{split}_traj_ids.npy',ids[selected])]:
                np.save(output/name,array,allow_pickle=False);r['output_sha256'][name]=sha256(output/name)
            r['splits'][split]=dict(parent_rows=len(index),rows=len(pos), users=int(raw.iloc[selected].user_id.nunique()))
        if (np.intersect1d(populations['train'],populations['validation']).size
                or np.intersect1d(raw.iloc[populations['train']].user_id,raw.iloc[populations['validation']].user_id).size):
            raise ValueError('TRAIN/VAL trajectory or user leakage')
        pp=data/'processed_train_traj.pkl';digest=sha256(pp)
        if digest!=prep['output_sha256'][pp.name]:raise ValueError('Prepared TRAIN changed')
        r['source_sha256'][str(pp)]=digest
        with pp.open('rb') as f: records=pickle.load(f)
        pos=np.load(output/'train_positions.npy',allow_pickle=False)
        records=[records[int(i)] for i in pos]
        if [int(x['traj_id']) for x in records] != ids[populations['train']].tolist():
            raise ValueError('Selected record IDs differ')
        r['normalization']=fit_normalization(records)
        r['normalization_fit_rows']=len(records)
        r['normalization_fit_points']=sum(len(x['dxy']) for x in records)
        for path,digest in r['source_sha256'].items():
            if sha256(path)!=digest:raise ValueError('Source changed during selection')
        r.update(status='completed',train_validation_user_overlap=0,
            limitation='Parent trip metadata and prepared TRAIN are read; statistics fit selected TRAIN only. No TEST GPS/labels or model weights consumed. Static road sharing inherited.')
    except BaseException:
        r.update(status='failed',error=traceback.format_exc());raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(output/'run.json',r)
    return r


def load_manifest(path, city):
    path=_owned(path);r=json.loads((path/'run.json').read_text())
    if (r.get('status')!='completed' or r.get('kind')!='stage234_pilot10_population'
        or r.get('policy')!=POLICY or r.get('seed')!=42 or r.get('city')!=city
        or r.get('fraction')!=.1 or r.get('test_dispatch_allowed') is not False
        or r.get('full_dispatch_allowed') is not False):
        raise ValueError('Exact completed pilot10 policy manifest required')
    hashes={str(path/'run.json'):sha256(path/'run.json')}
    for mapping in [r['source_sha256'],{str(ROOT/n):d for n,d in r['source_code_sha256'].items()},
                    {str(path/n):d for n,d in r['output_sha256'].items()}]:
        for name,digest in mapping.items():
            if sha256(name)!=digest:raise ValueError('Pilot source/artifact changed: '+name)
            hashes[name]=digest
    data=Path(r['source_data']);raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id','user_id']);arrays={}
    for split in SPLITS:
        parent=np.load(data/f'{split}_index.npy',allow_pickle=False)
        expected=select_positions(raw.traj_id.to_numpy()[parent],city,split)
        pos=np.load(path/f'{split}_positions.npy',allow_pickle=False)
        rows=np.load(path/f'{split}_raw_rows.npy',allow_pickle=False)
        ids=np.load(path/f'{split}_traj_ids.npy',allow_pickle=False)
        if (not np.array_equal(pos,expected) or not np.array_equal(rows,parent[pos])
            or not np.array_equal(ids,raw.traj_id.to_numpy()[rows])
            or len(ids)!=CITY_COUNTS[city][split]//10 or r['splits'][split]['rows']!=len(ids)):
            raise ValueError('Pilot population differs from deterministic selection')
        arrays[split]=dict(positions=pos,raw_rows=rows,traj_ids=ids)
    if np.intersect1d(raw.iloc[arrays['train']['raw_rows']].user_id,raw.iloc[arrays['validation']['raw_rows']].user_id).size:
        raise ValueError('Pilot TRAIN/VAL user overlap')
    return r,arrays,hashes


class PilotNativeDataset:
    def __init__(self, city, manifest, split='train'):
        if split not in SPLITS:raise ValueError('Pilot does not permit TEST')
        from .stage2_native_data import NativeStage2Dataset
        r,a,hashes=load_manifest(manifest,city)
        base=NativeStage2Dataset(ROOT/f'artifacts/stage2_native/{city}_20261114_attempt1',split,
                                view='full_native',ambiguity_policy='earliest')
        positions=a[split]['positions'];base.records=[base.records[int(i)] for i in positions]
        base.indices=base.indices[positions]
        if not np.array_equal(base.indices,a[split]['raw_rows']):raise ValueError('Native selected rows differ')
        if [int(x['traj_id']) for x in base.records]!=a[split]['traj_ids'].tolist():raise ValueError('Native selected IDs differ')
        if split=='train' and fit_normalization(base.records)!=r['normalization']:
            raise ValueError('Normalization is not fitted on selected TRAIN')
        source=base.source;source['cfg']=copy.deepcopy(source['cfg']);source['prepared']=copy.deepcopy(source['prepared'])
        source['prepared']['normalization']=r['normalization']
        for p,d in hashes.items():source['evidence'].check(p,d)
        self.base=base;self.source=source;self.record=r;self.manifest=Path(manifest).resolve()
        self.indices=base.indices;self.raw_ids=base.raw_ids;self.records=base.records
    def __len__(self):return len(self.base)
    def __getitem__(self,i):return self.base[i]


def main():
    p=argparse.ArgumentParser();p.add_argument('--city',required=True,choices=list(CITY_COUNTS))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.city,a.output)

if __name__=='__main__':main()
