"""Read-only source audit; only selected official-train rows enter caches/fitting."""
import argparse
from collections import Counter
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from .common import dump_json, revision, sha256
from .geometry import locate, project, road_line
from .segments import assign_occurrences


def prepare(args):
    rev = revision()
    start = time.monotonic()
    root = Path(args.data_root) / args.city
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    source_names = ["traj.parquet", "train_index.npy", "test_index.npy",
                    "rn/edge_info.csv", "rn/edge_graph.csv", "road_emb_128d.pt"]
    hashes = {n: sha256(root/n) for n in source_names}
    train_idx = np.load(root/"train_index.npy")
    test_idx = np.load(root/"test_index.npy")
    if len(set(train_idx) & set(test_idx)):
        raise ValueError("Official train/test indices overlap")
    rng = np.random.default_rng(args.split_seed)
    # Stronger than the draft's trip-random 5% validation: hold out entire users.
    # Only metadata are read here; no official test GPS/labels enter fitting.
    user_column = pq.read_table(root/"traj.parquet", columns=["user_id"]).column(0).to_numpy()
    user_order = rng.permutation(np.unique(user_column[train_idx]))
    nval_users = max(1, int(np.ceil(len(user_order) * 0.05)))
    val_users = set(user_order[:nval_users].tolist())
    val_mask = np.isin(user_column[train_idx], list(val_users))
    validation_pool = rng.permutation(train_idx[val_mask])
    training_pool = rng.permutation(train_idx[~val_mask])
    nval = len(validation_pool)
    splits = {"validation": validation_pool[:args.val_size],
              "train": training_pool[:args.train_size]}
    selected = set(np.concatenate(list(splits.values())).tolist())
    schema = pq.read_schema(root/"traj.parquet")
    cols = schema.names
    label = "call_type" if args.city == "porto" else "flag"
    needed = ["traj_id", "user_id", label, "time", "geometry", "cpath", "opath"]
    roads = pd.read_csv(root/"rn/edge_info.csv")
    lines = [road_line(wkt, args.city) for wkt in roads.geometry]
    records = {}
    reasons, dt_all, empty_ratios, points_per_route = Counter(), [], [], []
    rowpos = 0
    for batch in pq.ParquetFile(root/"traj.parquet").iter_batches(batch_size=8192, columns=needed):
        # Official indices are dataframe row indices; explicitly save both row index and traj_id.
        positions = [i for i in range(batch.num_rows) if rowpos+i in selected]
        if positions:
            rows = batch.take(positions).to_pylist()
            for offset, row in zip(positions, rows, strict=True):
                index = rowpos + offset
                try:
                    gps = np.asarray(row["geometry"], dtype=np.float64)
                    t = np.asarray(row["time"], dtype=np.float64)
                    opath = np.asarray(row["opath"], dtype=np.int64)
                    cpath = np.asarray(row["cpath"], dtype=np.int64)
                    if gps.ndim != 2 or gps.shape[1] != 2 or not 20 <= len(gps) <= 200:
                        raise ValueError("length_or_shape")
                    if len(t) != len(gps) or len(opath) != len(gps):
                        raise ValueError("unaligned_fields")
                    if not np.isfinite(gps).all() or not np.isfinite(t).all():
                        raise ValueError("nonfinite")
                    dt = np.diff(t)
                    if np.any(dt <= 0):
                        raise ValueError("nonpositive_dt")
                    if np.any(opath < 0) or np.any(opath >= len(lines)):
                        raise ValueError("invalid_road")
                    occurrence = assign_occurrences(opath, cpath)
                    fraction, offsets = locate(gps, opath, lines, args.city)
                    speed = np.r_[0, np.linalg.norm(np.diff(project(gps, args.city), axis=0), axis=1) / dt]
                    records[index] = dict(index=index, traj_id=int(row["traj_id"]),
                        user_id=int(row["user_id"]), label=int(row[label]), gps=gps, time=t,
                        opath=opath, cpath=cpath, occurrence=occurrence, fraction=fraction,
                        dxy_m=offsets, speed=speed)
                    dt_all.extend(dt.tolist())
                    empty_ratios.append(1-len(np.unique(occurrence))/len(cpath))
                    points_per_route.append(len(gps)/len(cpath))
                except ValueError as exc:
                    reasons[str(exc)] += 1
        rowpos += batch.num_rows
    data = {name: [records[int(i)] for i in indices if int(i) in records] for name, indices in splits.items()}
    train_ids = {r["traj_id"] for r in data["train"]}
    val_ids = {r["traj_id"] for r in data["validation"]}
    if train_ids & val_ids:
        raise ValueError("Trajectory-ID leakage")
    # Official split is trip-random: report vehicle and road overlap, never claim holdout.
    users = {k: {r["user_id"] for r in v} for k, v in data.items()}
    roadsets = {k: set(np.concatenate([r["cpath"] for r in v]).tolist()) for k, v in data.items()}
    emb = torch.load(root/"road_emb_128d.pt", map_location="cpu", weights_only=True)
    cache = dict(city=args.city, data=data, road_wkt=roads.geometry.tolist(),
                 road_emb=emb, source_hashes=hashes)
    with open(out/"cache.pkl", "wb") as f:
        pickle.dump(cache, f, protocol=5)
    manifest = {"status": "completed", "kind": "exploratory_data_audit", "git_revision": rev,
        "city": args.city, "split_seed": args.split_seed, "source_root": str(root),
        "source_hashes": hashes, "cache_sha256": sha256(out/"cache.pkl"),
        "official_train_count": len(train_idx), "official_test_count": len(test_idx),
        "official_index_overlap": 0, "validation_pool_size": nval,
        "split_policy":"official train only; 5% users held out; no vehicle overlap",
        "selected_row_indices": {k: v.tolist() for k,v in splits.items()},
        "kept_row_indices": {k: [r["index"] for r in v] for k,v in data.items()},
        "kept": {k:len(v) for k,v in data.items()}, "rejected":dict(reasons),
        "columns":cols, "point_timestamp_present":True,
        "dt_quantiles_seconds":np.quantile(dt_all,[0,.01,.5,.99,1]).tolist(),
        "mean_points_per_cpath_road":float(np.mean(points_per_route)),
        "mean_empty_cpath_fraction":float(np.mean(empty_ratios)),
        "vehicle_overlap":len(users["train"] & users["validation"]),
        "road_overlap":len(roadsets["train"] & roadsets["validation"]),
        "trip_overlap":0, "official_test_records_used":False,
        "parquet_batch_scan_contains_official_test_rows":True,
        "road_columns":roads.columns.tolist(),
        "road_attribute_nonnull":{c:float(roads[c].notna().mean()) for c in roads.columns if c!="geometry"},
        "coordinate_system":"source coordinates preserved; metric local projection; WGS84 vs GCJ02 not externally verified",
        "poi":"not present; coverage not yet audited",
        "cross_city_provenance":"not verified; no cross-city claim",
        "elapsed_seconds":time.monotonic()-start}
    dump_json(out/"manifest.json",manifest)
    print({k:manifest[k] for k in ("city","kept","rejected","dt_quantiles_seconds",
                                  "mean_points_per_cpath_road","vehicle_overlap")},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--city",choices=["porto","chengdu"],required=True)
    p.add_argument("--data-root",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--train-size",type=int,default=8192)
    p.add_argument("--val-size",type=int,default=1024)
    p.add_argument("--split-seed",type=int,default=20261113)
    prepare(p.parse_args())

