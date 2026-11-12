import argparse
from functools import partial
import json
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np
import shapely
import torch
from torch.utils.data import DataLoader

from .common import dump_json, revision, sha256
from .data import collate
from .geometry import project, reconstruct, road_line
from .model import BlockRQVAE
from .initialization import initialize_rq
from .priors import load_priors
from .segments import serialize_blocks, duration_seconds


def device_batch(batch,device):
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def health(codes,sizes=(32,64,128,256)):
    result=[]
    if codes.ndim!=2 or codes.shape[1]!=len(sizes):raise ValueError('Code width mismatch')
    for layer,size in enumerate(sizes):
        if np.any(codes[:,layer]<0) or np.any(codes[:,layer]>=size):raise ValueError('Code index out of range')
        counts=np.bincount(codes[:,layer],minlength=size)
        p=counts[counts>0]/counts.sum()
        result.append(dict(layer=layer+1,size=size,used=int((counts>0).sum()),
            utilization=float((counts>0).mean()),perplexity=float(np.exp(-(p*np.log(p)).sum())),
            max_share=float(p.max())))
    return result


@torch.no_grad()
def evaluate(model,loader,device,lines,city,save_tokens=False):
    model.eval()
    square,along_square,offset_square,total,nblocks=0.,0.,0.,0,0
    code_list=[]; token_counts=[]; tokens=[]; losses=[]
    duration_abs=[]; count_abs=[]; fraction_invalid=0
    motion_abs=[];motion_trip_abs=[]
    for cpu in loader:
        batch=device_batch(cpu,device)
        out=model(batch)
        if out.get("motion_prediction") is not None:
            motion=out["motion_prediction"].cpu().numpy();target=cpu["motion_target"].numpy()
            weight=cpu["motion_seconds"].numpy();valid=weight>0
            if valid.any():motion_abs.append(np.abs(motion[valid]-target[valid])*np.array([15.,1.]))
            for owner in range(len(cpu["records"])):
                select=(cpu["owner"].numpy()==owner)&valid
                if not select.any():continue
                pred=np.average(motion[select],axis=0,weights=weight[select])
                true=np.average(target[select],axis=0,weights=weight[select])
                motion_trip_abs.append(np.abs(pred-true)*np.array([15.,1.]))
        pred=out["percent"].cpu().numpy(); offsets=out["dxy"].cpu().numpy()*30
        codes=out["codes"].cpu().numpy(); code_list.append(codes)
        losses.append(float(out["loss"]))
        mapping={}
        for k,block in enumerate(cpu["live"]):
            n=len(block["indices"]); road=block["road"]
            frac=np.cumsum(pred[k,:n]); dxy=offsets[k,:n]
            gps=reconstruct(frac,dxy,road,lines,city)
            diff=project(gps,city)-project(block["reference_gps"],city)
            square+=(diff**2).sum()
            true_frac=np.cumsum(block["target_percent"])
            along_square+=((np.clip(frac,0,1)-true_frac)*lines[road].length)**2 @ np.ones(n)
            offset_square+=((dxy-block["dxy"]*30)**2).sum()
            total+=n; nblocks+=1
            fraction_invalid+=int(((frac<0)|(frac>1)).sum())
            dt=15 if city=="porto" else 10
            decoded_seconds=duration_seconds(block["duration"])
            duration_abs.append(abs(decoded_seconds-block["seconds"]))
            count_abs.append(abs(max(1,round(decoded_seconds/dt))-n))
            mapping[(int(cpu["owner"][k]),int(cpu["slot"][k]))]=k
        for owner,blocks in enumerate(cpu["blocks"]):
            roads=[]; cs=[]; ds=[]
            for slot,b in enumerate(blocks):
                roads.append(b["road"])
                if b["empty"]:
                    cs.append(None); ds.append(None)
                else:
                    k=mapping[(owner,slot)]; cs.append(codes[k].tolist()); ds.append(b["duration"])
            text=serialize_blocks(roads,cs,ds,model.quantizer.n_embed,model.code_prefixes)
            # Every marker, road ID, individual RQ layer code and duration is one token.
            count=sum(3 if c is None else 3+len(c) for c in cs)+2
            token_counts.append(count)
            if save_tokens:
                r=cpu["records"][owner]
                tokens.append(dict(traj_id=r["traj_id"],index=r["index"],text=text,
                                   codes=cs,roads=roads,durations=ds))
    codes=np.concatenate(code_list)
    metrics=dict(gps_rmse_m=float(np.sqrt(square/total)),
        along_road_rmse_m=float(np.sqrt(along_square/total)),
        offset_rmse_m=float(np.sqrt(offset_square/total)),
        loss=float(np.mean(losses)),points=total,blocks=nblocks,
        fraction_out_of_range=float(fraction_invalid/total),
        codebooks=health(codes,model.quantizer.n_embed),unique_tuples=int(len(np.unique(codes,axis=0))),
        quantizer_type=model.quantizer_type,pattern_tokens_per_block=len(model.quantizer.n_embed),
        pattern_vocab_size=sum(model.quantizer.n_embed),pattern_capacity_bits_per_block=float(sum(np.log2(model.quantizer.n_embed))),
        quantizer_trainable_parameters=sum(p.numel() for p in model.quantizer.parameters() if p.requires_grad),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        mean_tokens_per_trip=float(np.mean(token_counts)),
        mean_blocks_per_trip=float(nblocks/len(token_counts)),
        duration_mae_seconds=float(np.mean(duration_abs)),
        duration_only_point_count_mae=float(np.mean(count_abs)),
        reconstruction_alignment="oracle original point counts and time anchors; duration-conditioned; no LLM generation")
    if motion_abs:
        metrics["motion_auxiliary"]={
            "block_mae_speed_mps_stop_fraction":np.concatenate(motion_abs).mean(0).tolist(),
            "trip_mae_speed_mps_stop_fraction":np.stack(motion_trip_abs).mean(0).tolist(),
            "aggregation":"true backward interval seconds; auxiliary targets not supplied to encoder or decoder"}
    return metrics,tokens


def run(config):
    rev=revision()
    output=Path(config["output"]); output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    seed=config["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cudnn.benchmark=False
    # Record rather than promise bit-exact GPU determinism.
    torch.use_deterministic_algorithms(False)
    resolved=dict(config,git_revision=rev,cache_sha256=sha256(config["cache"]),
        prior_sha256=sha256(config["prior_path"]) if config.get("prior_path") else None,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch_version=torch.__version__,deterministic_algorithms=False,
        status="running")
    dump_json(output/"run.json",resolved)
    with open(config["cache"],"rb") as f:cache=pickle.load(f)
    prior=load_priors(config)
    if config.get("prior_condition") and prior is None:raise ValueError("Missing prior for conditioned decoder")
    city=cache["city"]
    roads=[np.asarray(shapely.from_wkt(w).coords) for w in cache["road_wkt"]]
    lines=[road_line(w,city) for w in cache["road_wkt"]]
    train=cache["data"]["train"][:config["train_size"]]
    val=cache["data"]["validation"][:config["val_size"]]
    loader_kwargs=dict(batch_size=config["batch_size"],num_workers=0,
        collate_fn=partial(collate,mode=config["mode"],city=city,road_geo=roads,
                           feature_mode=config.get("feature_mode","gps"),prior=prior))
    trainloader=DataLoader(train,shuffle=True,**loader_kwargs)
    valloader=DataLoader(val,shuffle=False,**loader_kwargs)
    device=torch.device(config["device"])
    model=BlockRQVAE(cache["road_emb"],context_layers=2,dropout=0.1,
                    block_position=config.get("block_position",True),
                    feature_mode=config.get("feature_mode","gps"),
                    motion_aux_weight=config.get("motion_aux_weight",0.),
                    prior_condition=config.get("prior_condition",False),
                    quantizer_type=config.get("quantizer_type","rq"),codebook_size=config.get("codebook_size",512),
                    fsq_levels=config.get("fsq_levels",(8,8,8))).to(device)
    if model.quantizer_type=="fsq" and config.get("quantizer_init")!="none":raise ValueError('FSQ has no kmeans initialization')
    if config.get("quantizer_init", "uniform") == "train_kmeans":
        model.eval()
        pool=[]; count=0
        # No validation data and no perturbation of the training RNG/shuffle.
        initloader=DataLoader(train,shuffle=False,generator=torch.Generator().manual_seed(20261113),**loader_kwargs)
        with torch.no_grad(), torch.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
            for cpu in initloader:
                z,_,_=model.latent(device_batch(cpu,device))
                pool.append(z); count+=len(z)
                if count>=4096:break
            initinfo=initialize_rq(model.quantizer,torch.cat(pool)[:4096],seed)
        dump_json(output/"initialization.json",initinfo)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config["epochs"],eta_min=1e-5)
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats()
    best=float("inf"); history=[]
    try:
        for epoch in range(config["epochs"]):
            epstart=time.monotonic(); model.train(); model.quantizer.reset_codebook_hit()
            sums=np.zeros(5); steps=0
            for cpu in trainloader:
                batch=device_batch(cpu,device); optimizer.zero_grad(set_to_none=True)
                out=model(batch)
                if not torch.isfinite(out["loss"]):raise RuntimeError("Non-finite training loss")
                out["loss"].backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config["gradient_clip"])
                if not torch.isfinite(grad):raise RuntimeError("Non-finite gradient")
                optimizer.step()
                sums += [float(out[k].detach()) for k in ("loss","percent_loss","dxy_loss","quant_loss","motion_aux_loss")]
                steps+=1
            metrics,_=evaluate(model,valloader,device,lines,city)
            row=dict(epoch=epoch+1,train=dict(zip(["loss","percent","dxy","quant","motion_aux"],(sums/steps).tolist())),
                     validation=metrics,seconds=time.monotonic()-epstart,lr=optimizer.param_groups[0]["lr"])
            history.append(row)
            with open(output/"history.jsonl","a") as f:f.write(json.dumps(row)+"\n")
            print(json.dumps(row),flush=True)
            if metrics["gps_rmse_m"] < best:
                best=metrics["gps_rmse_m"]
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                    config=resolved,epoch=epoch+1),output/"best.pt")
            scheduler.step()
        ckpt=torch.load(output/"best.pt",map_location=device,weights_only=False)
        model.load_state_dict(ckpt["model"])
        metrics,tokens=evaluate(model,valloader,device,lines,city,True)
        with open(output/"validation_tokens.pkl","wb") as f:pickle.dump(tokens,f)
        metrics.update(best_epoch=ckpt["epoch"],git_revision=rev,seed=seed,
            training_samples=len(train),validation_samples=len(val),
            elapsed_seconds=time.monotonic()-start,
            peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else 0)
        dump_json(output/"metrics.json",metrics)
        dump_json(output/"run.json",dict(resolved,status="completed",elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        dump_json(output/"run.json",dict(resolved,status="failed",error=repr(exc),elapsed_seconds=time.monotonic()-start))
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True)
    args=p.parse_args();run(json.loads(Path(args.config).read_text()))

