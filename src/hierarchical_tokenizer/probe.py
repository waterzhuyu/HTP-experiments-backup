"""Frozen trip-level linear probes, with road/time controls and no test fitting."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import shapely
import torch
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .common import dump_json, revision, sha256
from .data import collate
from .model import BlockRQVAE
from .priors import load_priors,point_priors,prior_trip_features
from .train import device_batch


def motion_targets(records,prior=None):
    """Duration-weighted raw observed speeds; no road/time-of-day typical values."""
    labels=[];means=[];stops=[];relative=[];congestion=[]
    for r in records:
        dt=np.diff(r["time"]);v=r["speed"][1:]
        if np.any(dt<=0):raise ValueError("Nonpositive time difference")
        labels.append(r["label"])
        means.append(np.sum(v*dt)/dt.sum())
        stops.append(np.sum(dt*(v<=.5))/dt.sum())
        if prior is not None:
            typical=point_priors(prior,r)[1:]
            relative.append(np.average(v/typical,weights=dt))
            congestion.append(np.average(v<.5*typical,weights=dt))
    result=dict(trip_type=np.asarray(labels),mean_speed_mps=np.asarray(means),stop_time_fraction=np.asarray(stops))
    if prior is not None:result.update(relative_mean_speed=np.asarray(relative),congestion_fraction=np.asarray(congestion))
    return result


def road_time_features(records, embedding, pooling="mean"):
    roads=[];times=[]
    for r in records:
        dt=np.diff(r["time"])
        if pooling=="mean":roads.append(embedding[np.asarray(r["cpath"],dtype=np.int64)].mean(0))
        elif pooling=="backward_seconds":roads.append(np.average(embedding[np.asarray(r["opath"][1:],dtype=np.int64)],axis=0,weights=dt))
        else:raise ValueError(pooling)
        times.append(np.log1p([len(r["gps"]),len(r["cpath"]),r["time"][-1]-r["time"][0],dt.mean(),dt.std()]))
    return np.stack(roads),np.asarray(times,dtype=np.float32)


@torch.no_grad()
def extract(model,records,cache,config,device,pooling="mean",prior=None):
    geos=[np.asarray(shapely.from_wkt(w).coords) for w in cache["road_wkt"]]
    loader=DataLoader(records,batch_size=8,shuffle=False,collate_fn=partial(collate,
        mode=config["mode"],city=cache["city"],road_geo=geos,feature_mode=config.get("feature_mode","gps"),prior=prior))
    pool={name:[] for name in ["P","Z",*[f"P_L{i+1}" for i in range(len(model.quantizer.n_embed))]]}
    for cpu in loader:
        b=device_batch(cpu,device)
        z,_,_=model.latent(b);q,c,_,_=model.quantizer(z)
        values={"P":q,"Z":z}
        for layer,value in enumerate(model.layer_vectors(c)):
            values[f"P_L{layer+1}"]=value
        for name,value in values.items():
            for owner in range(len(cpu["records"])):
                select=b["owner"]==owner
                if pooling=="mean":pooled=value[select].mean(0)
                elif pooling=="backward_seconds":
                    weight=b["motion_seconds"][select]
                    pooled=(value[select]*weight[:,None]).sum(0)/weight.sum()
                else:raise ValueError(pooling)
                pool[name].append(pooled.cpu().numpy())
    features={name:np.stack(value) for name,value in pool.items()}
    r,t=road_time_features(records,cache["road_emb"].cpu().numpy(),pooling)
    features.update(R=r,R_T=np.column_stack([r,t]),R_P=np.column_stack([r,features["P"]]),
        R_T_P=np.column_stack([r,t,features["P"]]),R_T_Z=np.column_stack([r,t,features["Z"]]))
    if prior is not None:
        s=np.stack([prior_trip_features(prior,r) for r in records])
        features.update(R_TS=np.column_stack([features["R_T"],s]),
            R_TS_P=np.column_stack([features["R_T"],s,features["P"]]),R_TS_Z=np.column_stack([features["R_T"],s,features["Z"]]))
    return features,motion_targets(records,prior)


def fit_probes(train_x,train_y,val_x,val_y):
    results={};estimators={}
    for arm in ["constant",*train_x]:
        tx=train_x["R"] if arm=="constant" else train_x[arm]
        vx=val_x["R"] if arm=="constant" else val_x[arm]
        results[arm]={};estimators[arm]={}
        for task,y in train_y.items():
            if task=="trip_type":
                if arm=="constant":estimator=DummyClassifier(strategy="most_frequent")
                else:estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight="balanced",
                    solver="lbfgs",max_iter=2000,tol=1e-4,random_state=42))
                estimator.fit(tx,y);pred=estimator.predict(vx)
                scores=dict(macro_f1=float(f1_score(val_y[task],pred,average="macro",zero_division=0)),
                    accuracy=float(accuracy_score(val_y[task],pred)),
                    balanced_accuracy=float(balanced_accuracy_score(val_y[task],pred)))
            else:
                estimator=DummyRegressor(strategy="mean") if arm=="constant" else make_pipeline(StandardScaler(),Ridge(alpha=10.,solver="svd"))
                estimator.fit(tx,y);pred=estimator.predict(vx)
                scores=dict(mae=float(mean_absolute_error(val_y[task],pred)),
                    rmse=float(np.sqrt(mean_squared_error(val_y[task],pred))),r2=float(r2_score(val_y[task],pred)))
            results[arm][task]=scores;estimators[arm][task]=estimator
    return results,estimators


def probe(args):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    run=Path(args.run);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((run/"run.json").read_text());device=torch.device("cuda")
    with open(cfg["cache"],"rb") as f:cache=pickle.load(f)
    prior=load_priors(cfg)
    metadata=dict(experiment_id=out.name,status="running",git_revision=rev,training_revision=cfg["git_revision"],
        training_config=cfg,checkpoint=str(run/"best.pt"),checkpoint_sha256=sha256(run/"best.pt"),
        cache_sha256=sha256(cfg["cache"]),seed=42,cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        prior_sha256=sha256(cfg["prior_path"]) if prior is not None else None,
        sample_unit="whole native trip; pooled nonempty road-block latents",pooling=args.pooling,
        road_pooling="mean cpath including empty" if args.pooling=="mean" else "observed opath weighted by backward seconds; same support as P/Z",
        split="same 1024 train / 256 validation; exploratory, not independent confirmation",
        tokenizer_frozen=True,tokenizer_training_added=0,official_test_records_used=False,
        classifiers="StandardScaler(train only)+LogisticRegression(C=1,class_weight=balanced,lbfgs,max_iter=2000,tol=1e-4,seed=42)",
        regressors="StandardScaler(train only)+Ridge(alpha=10,solver=svd); no clipping of predictions",
        targets="trip label; duration-weighted observed speed m/s; stop fraction v<=0.5m/s; with prior additionally relative mean speed and congestion fraction v<0.5*typical",
        prior_controls="R_TS adds backward-time-weighted mean/std typical speed /15 and mean log1p(typical)/log31" if prior is not None else None)
    dump_json(out/"run.json",metadata)
    try:
        model=BlockRQVAE(cache["road_emb"],block_position=cfg.get("block_position",True),feature_mode=cfg.get("feature_mode","gps"),motion_aux_weight=cfg.get("motion_aux_weight",0.),prior_condition=cfg.get("prior_condition",False),quantizer_type=cfg.get("quantizer_type","rq"),codebook_size=cfg.get("codebook_size",512),fsq_levels=cfg.get("fsq_levels",(8,8,8))).to(device).eval()
        ckpt=torch.load(run/"best.pt",map_location=device,weights_only=False);model.load_state_dict(ckpt["model"])
        torch.cuda.reset_peak_memory_stats()
        tx,ty=extract(model,cache["data"]["train"][:cfg["train_size"]],cache,cfg,device,args.pooling,prior)
        vx,vy=extract(model,cache["data"]["validation"][:cfg["val_size"]],cache,cfg,device,args.pooling,prior)
        metrics,estimators=fit_probes(tx,ty,vx,vy)
        np.savez_compressed(out/"features.npz",**{f"{split}_{k}":v for split,d in [("train",tx),("validation",vx)] for k,v in d.items()})
        with open(out/"probes.pkl","wb") as f:pickle.dump(estimators,f)
        deltas={task:1-metrics["R_T_P"][task]["mae"]/metrics["R_T"][task]["mae"] for task in ["mean_speed_mps","stop_time_fraction"]}
        deltas["trip_type_macro_f1"]=metrics["R_T_P"]["trip_type"]["macro_f1"]-metrics["R_T"]["trip_type"]["macro_f1"]
        result=dict(metrics=metrics,increment_over_road_time=deltas,
            proxy_gate_passed=all(deltas[t]>=.05 for t in ["mean_speed_mps","stop_time_fraction"]),
            feature_dimensions={k:v.shape[1] for k,v in tx.items()},
            label_counts={split:{int(k):int(n) for k,n in zip(*np.unique(y["trip_type"],return_counts=True))} for split,y in [("train",ty),("validation",vy)]},
            elapsed_seconds=time.monotonic()-started,peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20)
        if prior is not None:
            result["prior_proxy_increment"]={task:1-metrics["R_TS_P"][task]["mae"]/max(metrics["R_TS"][task]["mae"],1e-12)
                for task in ["relative_mean_speed","congestion_fraction"]}
            result["prior_proxy_gate_passed"]=all(v>=.05 for v in result["prior_proxy_increment"].values())
        dump_json(out/"metrics.json",result)
        dump_json(out/"run.json",dict(metadata,status="completed",elapsed_seconds=result["elapsed_seconds"]))
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        dump_json(out/"run.json",dict(metadata,status="failed",error=repr(exc)))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--run",required=True);parser.add_argument("--output",required=True)
    parser.add_argument("--pooling",choices=["mean","backward_seconds"],default="mean")
    probe(parser.parse_args())
