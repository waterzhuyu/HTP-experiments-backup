"""Fit the same traffic prior on all official TRAIN rows outside held-out users."""
import argparse
from collections import Counter
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import dump_json,revision,sha256
from .geometry import project
from .priors import fit_priors,coverage,TIMEZONES
from .segments import assign_occurrences


def allowed_rows(train_index,user_column,split_seed=20261113):
    rng=np.random.default_rng(split_seed)
    order=rng.permutation(np.unique(user_column[train_index]))
    held_out=order[:max(1,int(np.ceil(len(order)*.05)))]
    return train_index[~np.isin(user_column[train_index],held_out)],held_out


def prepare(args):
    rev=revision();started=time.monotonic();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    root=Path(args.data_root)
    with open(args.cache,'rb') as f:cache=pickle.load(f)
    city=cache['city'];source={n:sha256(root/n) for n in ['traj.parquet','train_index.npy','test_index.npy','rn/edge_info.csv']}
    if any(source[n]!=cache['source_hashes'][n] for n in source):raise ValueError('Raw source hashes differ from pilot cache')
    train_index=np.load(root/'train_index.npy');test_index=np.load(root/'test_index.npy')
    if np.intersect1d(train_index,test_index).size:raise ValueError('Official row overlap')
    meta=pq.read_table(root/'traj.parquet',columns=['user_id','traj_id'])
    users=meta.column('user_id').to_numpy();trips=meta.column('traj_id').to_numpy()
    if np.intersect1d(trips[train_index],trips[test_index]).size:raise ValueError('Official train/test trip-ID overlap')
    selected,held_out=allowed_rows(train_index,users)
    selected_mask=np.zeros(len(users),dtype=bool);selected_mask[selected]=True
    val_rows=np.array([r['index'] for r in cache['data']['validation']]);pilot_rows=np.array([r['index'] for r in cache['data']['train']])
    if np.any(selected_mask[val_rows]) or not np.all(selected_mask[pilot_rows]):raise ValueError('Split differs from pilot')
    if not all(r['user_id'] in held_out for r in cache['data']['validation']):raise ValueError('Validation user not held out')
    frame=pd.read_csv(root/'rn/edge_info.csv')
    if frame.geometry.tolist()!=cache['road_wkt']:raise ValueError('Road order mismatch')
    col='road_type' if city=='chengdu' else 'highway_type';types=frame[col].fillna('unknown').astype(str).tolist()
    records=[];reasons=Counter();pos=0
    columns=['traj_id','user_id','time','geometry','opath','cpath']
    for batch in pq.ParquetFile(root/'traj.parquet').iter_batches(batch_size=8192,columns=columns):
        offsets=np.flatnonzero(selected_mask[pos:pos+batch.num_rows])
        if len(offsets):
            for offset,row in zip(offsets,batch.take(offsets).to_pylist(),strict=True):
                try:
                    gps=np.asarray(row['geometry'],dtype=np.float64);t=np.asarray(row['time'],dtype=np.float64)
                    roads=np.asarray(row['opath'],dtype=np.int64);route=np.asarray(row['cpath'],dtype=np.int64)
                    if gps.ndim!=2 or gps.shape[1]!=2 or not 20<=len(gps)<=200:raise ValueError('length_or_shape')
                    if len(t)!=len(gps) or len(roads)!=len(gps):raise ValueError('unaligned')
                    if not np.isfinite(gps).all() or not np.isfinite(t).all():raise ValueError('nonfinite')
                    dt=np.diff(t)
                    if np.any(dt<=0):raise ValueError('nonpositive_dt')
                    if np.any(roads<0) or np.any(roads>=len(types)):raise ValueError('road_id')
                    assign_occurrences(roads,route)
                    speed=np.r_[0.,np.linalg.norm(np.diff(project(gps,city),axis=0),axis=1)/dt]
                    records.append(dict(index=int(pos+offset),traj_id=int(row['traj_id']),opath=roads,time=t,speed=speed))
                except ValueError as exc:reasons[str(exc)]+=1
        pos+=batch.num_rows
        if pos//8192%16==0:print(f'rows_scanned={pos} retained={len(records)}',flush=True)
    prior=fit_priors(records,types,TIMEZONES[city],20.)
    prior.update(cache_sha256=sha256(args.cache),fit_git_revision=rev,prior_scope='all official TRAIN excluding the entire held-out 5% user set')
    with open(out/'priors.pkl','wb') as f:pickle.dump(prior,f,protocol=5)
    fit_rows=np.asarray(prior['training_row_indices'],dtype=np.int64)
    np.save(out/'fit_row_indices.npy',fit_rows);np.save(out/'fit_traj_ids.npy',np.asarray(prior['training_traj_ids'],dtype=np.int64))
    counts=prior['road_bin_count'];den=float(counts.sum())
    summary=dict(status='completed',experiment_id=f'prior_full_{city}_20261113',git_revision=rev,city=city,
        command=f'uv run python -m hierarchical_tokenizer.priors_full --cache {args.cache} --data-root {args.data_root} --output {args.output}',
        cache_sha256=sha256(args.cache),source_hashes=source,prior_sha256=sha256(out/'priors.pkl'),
        fit_rows_sha256=sha256(out/'fit_row_indices.npy'),fit_traj_ids_sha256=sha256(out/'fit_traj_ids.npy'),
        timezone=TIMEZONES[city],road_type_column=col,types=prior['types'],strength=20.,floor_mps=1.,ceiling_mps=60.,
        split_seed=20261113,held_out_user_count=len(held_out),official_train_rows=len(train_index),eligible_rows=len(selected),retained_rows=len(records),
        pilot_train_rows_included=int(np.isin(pilot_rows,fit_rows).sum()),pilot_validation_rows_used=int(np.isin(val_rows,fit_rows).sum()),
        held_out_users_used=0,official_test_records_used=False,parquet_batch_scan_contains_official_test_rows=True,
        rejected_rows=dict(reasons),total_intervals=prior['total_intervals'],rejected_intervals=prior['rejected_intervals'],
        global_mean_mps=prior['global_mean_mps'],global_free_flow_p85_mps=prior['global_free_flow_p85_mps'],
        training_interval_coverage=dict(accepted_intervals=int(den),road_bin_below20_fraction=float(counts[counts<20].sum()/den),
            road_component_weight_mean=float(np.sum(counts*(counts/(counts+20)))/den)),
        pilot_train_coverage=coverage(prior,cache['data']['train']),validation_coverage=coverage(prior,cache['data']['validation']),
        elapsed_seconds=time.monotonic()-started)
    dump_json(out/'manifest.json',summary)
    print(f"completed {city}: retained={len(records)} validation_unseen={summary['validation_coverage']['road_bin_unseen_fraction']:.4f}",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',required=True);parser.add_argument('--data-root',required=True);parser.add_argument('--output',required=True)
    prepare(parser.parse_args())
