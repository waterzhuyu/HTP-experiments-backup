"""Full Notion split using unchanged official trajectory conversion function."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .common import dump_json, load_upstream, revision, sha256


def split_train_validation(train_index, users, seed=20261113):
    order = np.random.default_rng(seed).permutation(np.unique(users[train_index]))
    held_out = order[:max(1, int(np.ceil(.05 * len(order))))]
    mask = np.isin(users[train_index], held_out)
    return train_index[~mask], train_index[mask], held_out


def run(args):
    rev = revision()
    started = time.monotonic()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    source = Path(args.data_root) / args.city
    record = dict(experiment_id=args.experiment_id, status='running',
        git_revision=rev, city=args.city, split_seed=args.split_seed,
        command=' '.join(sys.argv), source=str(source), output=str(out),
        started_utc=datetime.now(timezone.utc).isoformat(), gpu_hours=0,
        scope='Full official TRAIN minus 5% user groups; full official TEST. No subsampling.')
    dump_json(out / 'run.json', record)
    try:
        names = ['traj.parquet', 'traj_rel_info.parquet', 'train_index.npy', 'test_index.npy',
                 'rn/edge_info.csv', 'rn/edge_graph.csv', 'road_emb_128d.pt', 'z_score.json']
        record['source_sha256'] = {n: sha256(source / n) for n in names}
        official_train = np.load(source / 'train_index.npy')
        test = np.load(source / 'test_index.npy')
        # fastparquet silently returns None for this source's nested geometry.
        # PyArrow preserves the actual nested arrays; row/index checks remain.
        frame = pd.read_parquet(source / 'traj.parquet', engine='pyarrow')
        rel = pd.read_parquet(source / 'traj_rel_info.parquet', engine='pyarrow')
        record['parquet_engine'] = 'pyarrow (nested-list compatibility fix; upstream fastparquet failed)'
        if len(frame) != len(rel) or not frame.index.equals(rel.index):
            raise ValueError('Trajectory/relative-target row alignment differs')
        if 'traj_id' in rel and not np.array_equal(frame.traj_id.to_numpy(), rel.traj_id.to_numpy()):
            raise ValueError('Relative-target trip IDs differ')
        frame = pd.concat([frame, rel[['path_percent', 'dx', 'dy']]], axis=1)
        del rel
        if len(np.unique(np.r_[official_train, test])) != len(frame):
            raise ValueError('Official split is not a disjoint complete partition')
        if np.min(np.r_[official_train, test]) != 0 or np.max(np.r_[official_train, test]) != len(frame)-1:
            raise ValueError('Invalid official row indices')
        users = frame.user_id.to_numpy()
        train, val, held_out = split_train_validation(official_train, users, args.split_seed)
        splits = {'train': train, 'validation': val, 'test': test}
        if len(np.unique(frame.traj_id)) != len(frame):
            raise ValueError('Duplicate trip IDs in raw source')
        record['counts'] = {k: len(v) for k, v in splits.items()}
        record['official_train_count'] = len(official_train)
        record['held_out_user_count'] = len(held_out)
        record['users'] = {k: len(np.unique(users[v])) for k, v in splits.items()}
        record['train_validation_user_overlap'] = int(len(np.intersect1d(users[train], users[val])))
        record['train_test_user_overlap'] = int(len(np.intersect1d(users[train], users[test])))
        record['validation_fraction_of_official_train'] = len(val)/len(official_train)
        record['split_caveat'] = 'Official TEST is trip-random and may share users/roads with TRAIN; no held-out-user/road test claim. Validation users are disjoint.'
        record['road_counts'] = {}
        road_sets = {}
        load_upstream()
        from preprocess_stage1 import traj_csv_to_pkl
        for name, indices in splits.items():
            np.save(out / (name + '_index.npy'), indices)
            data = frame.iloc[indices].reset_index(drop=True)
            lengths = data.geometry.map(len).to_numpy()
            route_lengths = data.cpath.map(len).to_numpy()
            if lengths.min() < 1 or route_lengths.min() < 1 or route_lengths.max() > 512:
                raise ValueError('Empty trajectory/route or route beyond official positional capacity')
            road_sets[name] = set(np.concatenate(data.cpath.to_numpy()).astype(int).tolist())
            record['road_counts'][name] = len(road_sets[name])
            record.setdefault('lengths', {})[name] = dict(points_min=int(lengths.min()), points_max=int(lengths.max()),
                points_mean=float(lengths.mean()), route_min=int(route_lengths.min()), route_max=int(route_lengths.max()))
            converted, z = traj_csv_to_pkl(args.city, data)
            if any(not np.isfinite(v).all() for row in converted for v in [row['gps_seq'], row['dxy'], row['percent_dist']]):
                raise ValueError('Nonfinite official conversion target')
            dest = out / ('processed_' + name + '_traj.pkl')
            with dest.open('wb') as f:
                pickle.dump(converted, f)
            record.setdefault('output_sha256', {})[dest.name] = sha256(dest)
            record['output_sha256'][name+'_index.npy'] = sha256(out/(name+'_index.npy'))
            if name == 'train':
                record['normalization'] = {k: float(v) for k, v in z.items()}
                dump_json(out / 'z_score.json', record['normalization'])
            del converted, data
            dump_json(out / 'run.json', record)
            print({'completed_split': name, 'rows': len(indices)}, flush=True)
        record['train_validation_road_overlap'] = len(road_sets['train'] & road_sets['validation'])
        record['train_test_road_overlap'] = len(road_sets['train'] & road_sets['test'])
        for name in ['rn', 'road_emb_128d.pt', 'traj.parquet', 'traj_rel_info.parquet']:
            (out / name).symlink_to(source / name)
        record['output_sha256']['z_score.json'] = sha256(out/'z_score.json')
        record['status'] = 'completed'
    except BaseException:
        record['status'] = 'failed'
        record['error'] = traceback.format_exc()
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic() - started
        dump_json(out / 'run.json', record)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--city', choices=['chengdu', 'porto'], required=True)
    p.add_argument('--data-root', default='/workspace/guozuyu/htp_data/traj_data')
    p.add_argument('--output', required=True)
    p.add_argument('--experiment-id', required=True)
    p.add_argument('--split-seed', type=int, default=20261113)
    run(p.parse_args())
