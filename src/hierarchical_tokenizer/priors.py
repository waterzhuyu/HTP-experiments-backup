"""TRAIN-only, shrinkage-smoothed road/day-type/half-hour speed statistics."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .common import dump_json,revision,sha256

TIMEZONES={"chengdu":"Asia/Shanghai","porto":"Europe/Lisbon"}


def time_bins(timestamps,timezone):
    zone=ZoneInfo(timezone)
    local=[datetime.fromtimestamp(float(t),zone) for t in timestamps]
    return np.asarray([int(t.weekday()>=5)*48+t.hour*2+t.minute//30 for t in local],dtype=np.int64)


def shrink(mean,count,parent,strength):
    weight=count/(count+strength)
    return weight*mean+(1-weight)*parent


def fit_priors(records,road_types,timezone,strength=20.):
    if strength<=0:raise ValueError("Shrinkage strength must be positive")
    types,type_id=np.unique(np.asarray(road_types,dtype=str),return_inverse=True)
    nr,nc=len(road_types),len(types)
    count=np.zeros((nr,96),dtype=np.int64);seconds=np.zeros((nr,96));distance=np.zeros((nr,96))
    cc=np.zeros((nc,96),dtype=np.int64);ct=np.zeros((nc,96));cd=np.zeros((nc,96))
    road_moving=defaultdict(list);class_moving=defaultdict(list);all_moving=[]
    rejected=0;total=0
    for r in records:
        roads=np.asarray(r["opath"][1:],dtype=np.int64);dt=np.diff(r["time"]);v=np.asarray(r["speed"][1:])
        bins=time_bins(r["time"][1:],timezone)
        valid=np.isfinite(v)&np.isfinite(dt)&(dt>0)&(v>=0)&(v<=60)&(roads>=0)&(roads<nr)
        rejected+=int((~valid).sum());total+=len(valid)
        roads,bins,dt,v=roads[valid],bins[valid],dt[valid],v[valid]
        classes=type_id[roads]
        for dest,ids in [(count,(roads,bins)),(cc,(classes,bins))]:np.add.at(dest,ids,1)
        for dest,ids in [(seconds,(roads,bins)),(ct,(classes,bins))]:np.add.at(dest,ids,dt)
        for dest,ids in [(distance,(roads,bins)),(cd,(classes,bins))]:np.add.at(dest,ids,dt*v)
        for road,cls,speed in zip(roads,classes,v,strict=True):
            if speed>.5:
                road_moving[int(road)].append(float(speed));class_moving[int(cls)].append(float(speed));all_moving.append(float(speed))
    if seconds.sum()<=0:raise ValueError("No valid TRAIN speed intervals")
    global_mean=float(distance.sum()/seconds.sum())
    class_count=cc.sum(1);class_seconds=ct.sum(1)
    class_raw=np.divide(cd.sum(1),class_seconds,out=np.full(nc,global_mean),where=class_seconds>0)
    class_mean=shrink(class_raw,class_count,global_mean,strength)
    class_bin_raw=np.divide(cd,ct,out=np.broadcast_to(class_mean[:,None],ct.shape).copy(),where=ct>0)
    class_bin=shrink(class_bin_raw,cc,class_mean[:,None],strength)
    road_raw=np.divide(distance,seconds,out=class_bin[type_id].copy(),where=seconds>0)
    typical=np.clip(shrink(road_raw,count,class_bin[type_id],strength),1.,60.).astype(np.float32)
    global_ff=float(np.quantile(all_moving,.85)) if all_moving else 1.
    class_ff=np.array([shrink(np.quantile(class_moving[i],.85) if class_moving[i] else global_ff,
        len(class_moving[i]),global_ff,strength) for i in range(nc)])
    ff=np.array([shrink(np.quantile(road_moving[i],.85) if road_moving[i] else class_ff[type_id[i]],
        len(road_moving[i]),class_ff[type_id[i]],strength) for i in range(nr)])
    ff=np.clip(ff,1.,60.).astype(np.float32)
    road_count=count.sum(1);ordered=np.sort(road_count)
    percentile=(np.searchsorted(ordered,road_count,'left')+np.searchsorted(ordered,road_count,'right')+1)/(2*nr)
    return dict(timezone=timezone,strength=float(strength),road_types=list(road_types),types=types.tolist(),type_id=type_id,
        typical_mps=typical,free_flow_p85_mps=ff,relative_curve=typical/ff[:,None],
        road_bin_count=count,class_bin_count=cc,road_count=road_count,volume_percentile=percentile,
        class_mean_mps=class_mean,global_mean_mps=max(1.,global_mean),global_free_flow_p85_mps=max(1.,global_ff),
        training_row_indices=[int(r["index"]) for r in records],training_traj_ids=[int(r["traj_id"]) for r in records],
        total_intervals=total,rejected_intervals=rejected,fit_records=len(records))


def point_priors(prior,record):
    roads=np.asarray(record["opath"],dtype=np.int64);bins=time_bins(record["time"],prior["timezone"])
    known=(roads>=0)&(roads<len(prior["typical_mps"]))
    values=np.full(len(roads),prior["global_mean_mps"],dtype=np.float32)
    values[known]=prior["typical_mps"][roads[known],bins[known]]
    return values


def prior_trip_features(prior,record):
    v=point_priors(prior,record)[1:];dt=np.diff(record["time"])
    mean=np.average(v,weights=dt);std=np.sqrt(np.average((v-mean)**2,weights=dt))
    return np.array([mean/15.,std/15.,np.average(np.log1p(v),weights=dt)/np.log(31)],dtype=np.float32)


def load_priors(config):
    if not config.get("prior_path"):return None
    with open(config["prior_path"],"rb") as f:prior=pickle.load(f)
    if prior.get("cache_sha256")!=sha256(config["cache"]):raise ValueError("Prior/cache hash mismatch")
    return prior


def coverage(prior,records):
    counts=[];class_counts=[];values=[];roads=[];bins_all=[]
    for r in records:
        rr=np.asarray(r["opath"][1:],dtype=np.int64);bb=time_bins(r["time"][1:],prior["timezone"])
        counts.extend(prior["road_bin_count"][rr,bb].tolist());class_counts.extend(prior["class_bin_count"][prior["type_id"][rr],bb].tolist())
        values.extend(point_priors(prior,r)[1:].tolist());roads.extend(rr.tolist());bins_all.extend(bb.tolist())
    n=np.asarray(counts);cn=np.asarray(class_counts);rr=np.asarray(roads);values=np.asarray(values)
    return dict(intervals=len(n),road_bin_unseen_fraction=float((n==0).mean()),
        road_bin_below20_fraction=float((n<20).mean()),class_bin_unseen_fraction=float((cn==0).mean()),
        road_unseen_fraction=float((prior["road_count"][rr]==0).mean()),
        road_bin_count_quantiles=np.quantile(n,[0,.5,.9,.99,1]).tolist(),
        typical_mps_quantiles=np.quantile(values,[0,.01,.5,.99,1]).tolist(),
        road_component_weight_mean=float(np.mean(n/(n+prior["strength"]))),
        time_bins_seen=int(len(np.unique(bins_all))))


def prepare(args):
    rev=revision();start=time.monotonic();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    with open(args.cache,"rb") as f:cache=pickle.load(f)
    city=cache["city"];frame=pd.read_csv(args.road_info)
    if len(frame)!=len(cache["road_wkt"]) or frame.geometry.tolist()!=cache["road_wkt"]:raise ValueError("Road metadata not aligned with cache")
    col="road_type" if city=="chengdu" else "highway_type"
    road_types=frame[col].fillna("unknown").astype(str).tolist()
    train=cache["data"]["train"][:1024];val=cache["data"]["validation"][:256]
    if {r['traj_id'] for r in train}&{r['traj_id'] for r in val}:raise ValueError("Trip overlap")
    prior=fit_priors(train,road_types,TIMEZONES[city],20.)
    prior.update(cache_sha256=sha256(args.cache),fit_git_revision=rev)
    with open(out/"priors.pkl","wb") as f:pickle.dump(prior,f,protocol=5)
    starts=[r["time"][0] for r in train]
    summary=dict(status="completed",experiment_id=f"prior_{city}_20261113",git_revision=rev,city=city,
        command=f"uv run python -m hierarchical_tokenizer.priors --cache {args.cache} --road-info {args.road_info} --output {args.output}",
        cache_sha256=sha256(args.cache),road_info_sha256=sha256(args.road_info),prior_sha256=sha256(out/"priors.pkl"),
        timezone=prior["timezone"],road_type_column=col,types=prior["types"],
        training_rows=prior["training_row_indices"],training_traj_ids=prior["training_traj_ids"],
        fitting_split="fixed 1024 TRAIN only; validation lookup for coverage only; no official test",seed="none (deterministic statistics)",
        training_start_epoch_range=[min(starts),max(starts)],total_intervals=prior["total_intervals"],
        rejected_intervals=prior["rejected_intervals"],rejection="nonfinite, nonpositive dt, invalid road, speed outside [0,60]m/s; only for statistics fitting",
        global_mean_mps=prior["global_mean_mps"],global_free_flow_p85_mps=prior["global_free_flow_p85_mps"],
        train_coverage=coverage(prior,train),validation_coverage=coverage(prior,val),
        strength=20.,floor_mps=1.,ceiling_mps=60.,roads=len(road_types),elapsed_seconds=time.monotonic()-start)
    dump_json(out/"manifest.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--cache",required=True);parser.add_argument("--road-info",required=True);parser.add_argument("--output",required=True)
    prepare(parser.parse_args())
