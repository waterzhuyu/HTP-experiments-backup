import numpy as np
import torch
from .segments import boundaries, duration_bin
from .geometry import project
from .priors import point_priors

BOUNDS = {"porto": (-8.69,41.13,-8.55,41.19),
          "chengdu": (103.92,30.56,104.21,30.79)}


def motion_features(record, city, typical_speed=None):
    """Past-only point features; timestamps and velocities are in seconds/metres."""
    xy=project(record["gps"],city)
    dt=np.r_[0.,np.diff(record["time"])]
    if np.any(dt[1:]<=0):
        raise ValueError("Motion features require strictly increasing timestamps")
    speed=np.zeros(len(dt))
    speed[1:]=np.linalg.norm(np.diff(xy,axis=0),axis=1)/dt[1:]
    if typical_speed is not None:
        if len(typical_speed)!=len(speed) or np.any(np.asarray(typical_speed)<=0):raise ValueError("Invalid typical speed")
        speed=speed/typical_speed
    valid=np.ones(len(dt));valid[0]=0
    return np.column_stack([record["fraction"],record["dxy_m"]/30,
        np.log1p(speed)/np.log(31),np.log1p(dt)/np.log(31),valid]).astype(np.float32)


def ablate_content(batch, feature_mode="gps"):
    """Hold masks/time support fixed while replacing GPS-derived input content."""
    altered=dict(batch);x=batch["x"].clone()
    mask=torch.arange(x.shape[1],device=x.device)[None]<batch["lengths"][:,None]
    if feature_mode=="gps":
        x[mask]=0.5
    elif feature_mode in {"local_motion","local_motion_relative"}:
        value=x[mask].clone();value[:,:4]=0;value[:,0]=0.5
        x[mask]=value
    else:
        raise ValueError(feature_mode)
    altered["x"]=x
    return altered


def block_motion_target(record, indices):
    """Assign each observed backward interval to the block of its endpoint."""
    idx=np.asarray(indices);valid=idx[idx>0]
    if not len(valid):return np.zeros(2,dtype=np.float32),0.
    dt=record["time"][valid]-record["time"][valid-1]
    if np.any(dt<=0):raise ValueError("Motion target requires positive seconds")
    speed=record["speed"][valid];seconds=float(dt.sum())
    target=np.array([np.sum(speed*dt)/seconds/15.,np.sum(dt*(speed<=.5))/seconds],dtype=np.float32)
    return target,seconds


def make_blocks(record, mode, city):
    blocks = []
    default_dt = 15.0 if city == "porto" else 10.0
    for occurrence, idx in boundaries(record, mode):
        road = int(record["cpath"][occurrence])
        if not len(idx):
            blocks.append(dict(road=road, indices=idx, empty=True))
            continue
        # Each sampled point owns a half-open interval [t_i,t_{i+1}); last point
        # has the TRAIN-independent city cadence. Singleton blocks have dt support.
        times = record["time"][idx]
        next_t = record["time"][idx[-1]+1] if idx[-1]+1 < len(record["time"]) else times[-1]+default_dt
        seconds = float(next_t-times[0])
        frac = record["fraction"][idx]
        motion_target,motion_seconds=block_motion_target(record,idx)
        blocks.append(dict(road=road, indices=idx, empty=False,
            gps=record["gps"][idx], target_percent=np.r_[frac[0],np.diff(frac)].astype(np.float32),
            dxy=(record["dxy_m"][idx]/30).astype(np.float32),
            duration=duration_bin(seconds), seconds=seconds,
            times=times, reference_gps=record["gps"][idx],
            motion_target=motion_target,motion_seconds=motion_seconds))
    return blocks


def collate(records, mode, city, road_geo, feature_mode="gps", prior=None):
    if feature_mode not in {"gps","local_motion","local_motion_relative"}:raise ValueError(feature_mode)
    if feature_mode=="local_motion_relative" and prior is None:raise ValueError("Relative motion requires TRAIN prior")
    all_blocks = [make_blocks(r,mode,city) for r in records]
    nseg = max(map(len,all_blocks))
    owner, slot, live = [], [], []
    for i,blocks in enumerate(all_blocks):
        for j,b in enumerate(blocks):
            if not b["empty"]:
                owner.append(i); slot.append(j); live.append(b)
    lengths = torch.tensor([len(b["indices"]) for b in live],dtype=torch.long)
    if not len(live):
        raise ValueError("Batch has no observed points")
    maxp = int(lengths.max())
    x = torch.zeros(len(live),maxp,2 if feature_mode=="gps" else 6)
    percent = torch.zeros(len(live),maxp)
    dxy = torch.zeros(len(live),maxp,2)
    lo=np.array(BOUNDS[city][:2]); hi=np.array(BOUNDS[city][2:])
    typical=[point_priors(prior,r) for r in records] if prior is not None else None
    features=[motion_features(r,city,typical[i] if feature_mode=="local_motion_relative" else None)
              for i,r in enumerate(records)] if feature_mode!="gps" else None
    block_priors=[]
    for k,b in enumerate(live):
        n=len(b["indices"])
        values=features[owner[k]][b["indices"]] if features is not None else ((b["gps"]-lo)/(hi-lo)).astype(np.float32)
        x[k,:n]=torch.from_numpy(values)
        percent[k,:n]=torch.from_numpy(b["target_percent"])
        dxy[k,:n]=torch.from_numpy(b["dxy"])
        if typical is not None:
            r=records[owner[k]];idx=b["indices"];valid=idx[idx>0]
            if len(valid):value=np.average(typical[owner[k]][valid],weights=r["time"][valid]-r["time"][valid-1])
            else:value=typical[owner[k]][idx].mean()
            block_priors.append(value/15.)
    roads=torch.tensor([b["road"] for b in live],dtype=torch.long)
    geos=[torch.tensor(road_geo[int(r)],dtype=torch.float32) for r in roads]
    geo_lengths=torch.tensor([len(g) for g in geos],dtype=torch.long)
    geo=torch.nn.utils.rnn.pad_sequence(geos,batch_first=True)
    geo=(geo-torch.tensor(lo,dtype=torch.float32))/torch.tensor(hi-lo,dtype=torch.float32)
    result=dict(x=x,lengths=lengths,percent=percent,dxy=dxy,roads=roads,
        motion_target=torch.tensor(np.stack([b["motion_target"] for b in live])),
        motion_seconds=torch.tensor([b["motion_seconds"] for b in live],dtype=torch.float32),
        road_geo=geo,road_geo_lengths=geo_lengths,
        owner=torch.tensor(owner),slot=torch.tensor(slot),
        segment_lengths=torch.tensor([len(b) for b in all_blocks]),
        segment_count=nseg,duration=torch.tensor([b["duration"] for b in live]),
        records=records,blocks=all_blocks,live=live)
    if typical is not None:result["speed_prior"]=torch.tensor(block_priors,dtype=torch.float32)[:,None]
    return result

