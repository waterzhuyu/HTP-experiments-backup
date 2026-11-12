"""Frozen-token diagnostics; no additional training or test-set reads."""
import argparse
import os
from functools import partial
import json
from pathlib import Path
import pickle
import types
import time
import numpy as np
import shapely
import torch
from torch.utils.data import DataLoader
from .common import dump_json,revision,sha256
from .data import collate,ablate_content
from .geometry import road_line
from .model import BlockRQVAE
from .priors import load_priors
from .segments import duration_seconds
from .train import device_batch,evaluate


def length_state(lengths):
    parities=[]
    for _ in range(3):
        parities.append(lengths.remainder(2).bool())
        lengths=(lengths+1)//2
    return lengths,parities


def diagnose(args):
    rev=revision();torch.set_num_threads(4);started=time.monotonic()
    run=Path(args.run);config=json.loads((run/"run.json").read_text())
    with open(config["cache"],"rb") as f:cache=pickle.load(f)
    prior=load_priors(config)
    city=cache["city"];mode=config["mode"];device=torch.device("cuda")
    feature_mode=config.get("feature_mode","gps")
    geos=[np.asarray(shapely.from_wkt(w).coords) for w in cache["road_wkt"]]
    lines=[road_line(w,city) for w in cache["road_wkt"]]
    val=cache["data"]["validation"][:config["val_size"]]
    loader=DataLoader(val,batch_size=8,shuffle=False,
        collate_fn=partial(collate,mode=mode,city=city,road_geo=geos,feature_mode=feature_mode,prior=prior))
    model=BlockRQVAE(cache["road_emb"],block_position=config.get("block_position",True),
                    feature_mode=feature_mode,motion_aux_weight=config.get("motion_aux_weight",0.),
                    prior_condition=config.get("prior_condition",False),quantizer_type=config.get("quantizer_type","rq"),codebook_size=config.get("codebook_size",512),fsq_levels=config.get("fsq_levels",(8,8,8))).to(device).eval()
    ckpt=torch.load(run/"best.pt",map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model"])
    base_encode=model.encode; base_forward=model.forward
    results={"diagnostic_git_revision":rev,"training_git_revision":config["git_revision"],
        "checkpoint":str(run/"best.pt"),"seed":42,"split":"same fixed validation; exploratory",
        "checkpoint_sha256":sha256(run/"best.pt"),"cache_sha256":sha256(config["cache"]),
        "prior_sha256":sha256(config["prior_path"]) if config.get("prior_path") else None,
        "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
        "prior_condition_held_fixed":config.get("prior_condition",False),
        "duration_only_prior_condition_uses_observed_timestamps":config.get("prior_condition",False),
        "training_added":0,"feature_mode":feature_mode,"quantizer_type":config.get("quantizer_type","rq"),
        "content_intervention":"GPS=.5" if feature_mode=="gps" else "fraction=.5, dx=dy=speed=0; dt and velocity-valid retained"}
    agreement=[]
    with torch.no_grad():
        for cpu in loader:
            b=device_batch(cpu,device)
            _,codes,*_=base_encode(b)
            altered=ablate_content(b,feature_mode)
            _,constant,*_=base_encode(altered)
            agreement.append((codes==constant).cpu().numpy())
    equal=np.concatenate(agreement)
    results["constant_gps_code_agreement_per_layer"]=equal.mean(0).tolist()
    results["constant_gps_full_tuple_agreement"]=float(equal.all(1).mean())
    results["original"],_=evaluate(model,loader,device,lines,city)
    gen=torch.Generator(device=device).manual_seed(42)
    def shuffled(self,b):
        q,c,loss,info,lens,parities=base_encode(b)
        order=torch.randperm(len(q),generator=gen,device=q.device)
        return q[order],c[order],loss,info,lens,parities
    model.encode=types.MethodType(shuffled,model)
    results["shuffled_patterns"],_=evaluate(model,loader,device,lines,city)
    model.encode=base_encode
    def constant(self,b):
        return base_encode(ablate_content(b,feature_mode))
    model.encode=types.MethodType(constant,model)
    results["constant_gps"],_=evaluate(model,loader,device,lines,city)
    model.encode=base_encode
    clipped=[]
    def duration_forward(self,b):
        q,c,_,_,_,_=base_encode(b)
        dt=15 if city=="porto" else 10
        counts=[max(1,round(duration_seconds(int(d))/dt)) for d in b["duration"]]
        clipped.extend([n>200 for n in counts])
        nhat=torch.tensor([min(n,200) for n in counts],device=device)
        lens,parities=length_state(nhat)
        p,d,_=self.decode(q,b,lens,parities)
        pred=torch.zeros_like(b["percent"]);off=torch.zeros_like(b["dxy"])
        # Only metric alignment uses reference timestamps; generation uses duration
        # codes/cadence, never the original point count or parity.
        for k,block in enumerate(b["live"]):
            n=int(nhat[k]);times=np.arange(n)*dt
            query=block["times"]-block["times"][0]
            frac=p[k,:n].cumsum(0).cpu().numpy()
            target_frac=np.interp(query,times,frac)
            pred[k,:len(query)]=torch.tensor(np.r_[target_frac[0],np.diff(target_frac)],device=device)
            dxy=d[k,:n].cpu().numpy()
            interpolated=np.column_stack([np.interp(query,times,dxy[:,j]) for j in range(2)])
            off[k,:len(query)]=torch.tensor(interpolated,device=device)
        mask=torch.arange(pred.shape[1],device=device)[None]<b["lengths"][:,None]
        loss=((pred[mask]-b["percent"][mask])**2).mean()+((off[mask]-b["dxy"][mask])**2).mean()
        return dict(percent=pred,dxy=off,mask=mask,codes=c,loss=loss)
    model.forward=types.MethodType(duration_forward,model)
    results["duration_only"],_=evaluate(model,loader,device,lines,city)
    results["duration_only"]["reconstruction_alignment"]="duration-code counts (clamped to 200); city cadence; linear fraction/offset interpolation onto reference timestamps solely for scoring; endpoint hold beyond generated support"
    results["duration_only_count_clip_fraction"]=float(np.mean(clipped))
    base=results["original"]["gps_rmse_m"]
    results["gps_rmse_relative_changes"]={arm:results[arm]["gps_rmse_m"]/base-1 for arm in ["shuffled_patterns","constant_gps","duration_only"]}
    results["elapsed_seconds"]=time.monotonic()-started
    results["peak_gpu_memory_mib"]=torch.cuda.max_memory_allocated()/2**20
    dump_json(run/"diagnostics.json",results)
    print(json.dumps({k:v for k,v in results.items() if k not in ["original","shuffled_patterns","constant_gps","duration_only"]}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",required=True)
    diagnose(p.parse_args())

