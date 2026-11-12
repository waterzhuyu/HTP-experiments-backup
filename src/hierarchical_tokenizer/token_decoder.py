"""Decode discrete blocks without reference GPS, times, point counts, or encoder."""
import numpy as np
import shapely
import torch

from .data import BOUNDS
from .diagnostics import length_state
from .geometry import road_line,reconstruct
from .segments import parse_blocks,duration_seconds


@torch.no_grad()
def decode_trajectory(text, model, road_wkt, city, mode='road'):
    if model.prior_condition:raise ValueError('Observed-time prior conditioning is not generative')
    if mode not in {'road','road8'}:raise ValueError(mode)
    blocks=parse_blocks(text,model.quantizer.n_embed,model.code_prefixes)
    if any(not 0<=r<len(road_wkt) for r,_,_ in blocks):raise ValueError('Road ID outside static map')
    live=[b for b in blocks if b[1] is not None]
    if not live:raise ValueError('All-EMPTY trajectory has no generated GPS')
    device=next(model.parameters()).device;model.eval()
    cadence=15. if city=='porto' else 10.
    max_count=8 if mode=='road8' else 200
    raw=[max(1,round(duration_seconds(d)/cadence)) for _,_,d in live]
    counts=[min(n,max_count) for n in raw]
    lens,parities=length_state(torch.tensor(counts,device=device))
    codes=torch.tensor([c for _,c,_ in live],device=device,dtype=torch.long)
    quant=model.quantizer.encode(codes.T)
    geos=[torch.tensor(np.asarray(shapely.from_wkt(road_wkt[r]).coords),dtype=torch.float32) for r,_,_ in live]
    geo_lengths=torch.tensor([len(g) for g in geos],device=device)
    lo=torch.tensor(BOUNDS[city][:2],dtype=torch.float32);hi=torch.tensor(BOUNDS[city][2:],dtype=torch.float32)
    geo=(torch.nn.utils.rnn.pad_sequence(geos,batch_first=True)-lo)/(hi-lo)
    batch=dict(duration=torch.tensor([d for _,_,d in live],device=device),
        roads=torch.tensor([r for r,_,_ in live],device=device),road_geo=geo.to(device),road_geo_lengths=geo_lengths)
    predicted,offsets,_=model.decode(quant,batch,lens,parities)
    gps=[];times=[];roads=[];fraction_invalid=0;clock=0.
    line_cache={r:road_line(road_wkt[r],city) for r,_,_ in live}
    for k,((road,_,dur),n) in enumerate(zip(live,counts,strict=True)):
        fraction=predicted[k,:n].cumsum(0).cpu().numpy();dxy=offsets[k,:n].cpu().numpy()*30
        fraction_invalid+=int(((fraction<0)|(fraction>1)).sum())
        gps.append(reconstruct(fraction,dxy,road,line_cache,city))
        times.append(clock+np.arange(n)*cadence);roads.extend([road]*n)
        clock+=duration_seconds(dur)
    time=np.concatenate(times)
    if len(time)>1 and np.any(np.diff(time)<=0):raise ValueError('Generated timestamps are not strictly increasing')
    return dict(gps=np.concatenate(gps),relative_time=time,opath=np.asarray(roads),
        emitted_route=np.asarray([r for r,_,_ in blocks]),point_counts=np.asarray(counts),
        raw_point_counts=np.asarray(raw),support_seconds=float(clock),
        point_count_clipped_blocks=int(sum(a!=b for a,b in zip(raw,counts))),
        fraction_out_of_range=float(fraction_invalid/sum(counts)),
        alignment='Generated city-cadence anchors and duration-code block starts; no reference timestamps/counts')
