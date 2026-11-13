"""E5 native/prefix export adapters with explicit observed-view provenance."""
import numpy as np
import torch

from .stage2_encode_run import inference_groups
from .stage2_native_encode import encode_native_batch
from .stage2_prefix import checked_pair, FAILURE_INPUT
from .stage2_segments import road_blocks, point_block_ids, duration_code
from .stage3_e5 import (E5Rule, observed_motion, rule_road_blocks, e5_segments,
                       serialize_e5, parse_e5)
from .stage3_e5_io import frozen_model, encode_e5_native_batch


def layout(route, occurrence, times, gps, rule):
    if rule is None:
        observed_motion(gps,times)  # same valid GPS/time domain as rule arm
        return road_blocks(route,occurrence,times,variant='E3-c')
    if not isinstance(rule,E5Rule):
        raise ValueError('Explicit frozen E5 rule or road-only None required')
    return rule_road_blocks(route,occurrence,times,gps,rule=rule)['blocks']


def validate_encoded_row(row, *, view, num_roads):
    if (view not in {'full_native','prefix80'} or row.get('view')!=view
            or type(row.get('traj_id')) is not int or row['traj_id']<0
            or type(row.get('selected_points')) is not int or row['selected_points']<1):
        raise ValueError('Encoded identity/view/point count invalid')
    if view=='prefix80':
        digest=row.get('selected_input_sha256','')
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Authenticated selected-view fingerprint required')
    if row.get('status')=='missing_match_input':
        if (view!='prefix80' or row.get('match_status') not in {'unmatched_no_candidate','unmatched_disconnected'}
                or row.get('input_text')!=FAILURE_INPUT or row.get('codes') is not None
                or row.get('route') is not None or row.get('block_counts') is not None
                or row.get('block_duration_s') is not None):
            raise ValueError('Matching failure must retain only the shared missing-input marker')
        return
    if row.get('status')!='encoded':
        raise ValueError('Engineering failures cannot be silently converted to missing input')
    if view=='prefix80' and row.get('match_status')!='matched':
        raise ValueError('Encoded prefix must come from successful independent matching')
    route=row.get('route')
    if (not isinstance(route,list) or not route
            or any(type(r) is not int or not 0<=r<num_roads for r in route)):
        raise ValueError('Explicit valid original road occurrences required')
    segments=parse_e5(row['input_text'],num_roads=num_roads,given_route=route)
    counts,durations,codes=row.get('block_counts'),row.get('block_duration_s'),row.get('codes')
    if (not isinstance(counts,list) or not counts or any(type(n) is not int or n<1 for n in counts)
            or sum(counts)!=row['selected_points'] or not isinstance(durations,list)
            or len(durations)!=len(counts) or any(type(d) not in (int,float) or not np.isfinite(d) or d<0 for d in durations)):
        raise ValueError('Complete nonempty point and duration support required')
    flattened=[u for s in segments for u in s.units]
    if (len(flattened)!=len(counts) or not isinstance(codes,list)
            or any(not isinstance(c,list) or len(c)!=4 or any(type(x) is not int for x in c) for c in codes)
            or codes!=[list(u.code) for u in flattened]
            or [duration_code(d) for d in durations]!=[u.length for u in flattened]):
        raise ValueError('Actual code/duration arrays differ from serialized E5 grammar')


@torch.no_grad()
def encode_e5_prefix_batch(model, views, matches, *, rule, mbr, num_roads):
    """Construct the tensor from authenticated cropped GPS only.

    Does not reinterpret a prefix as full_native and never accepts native caches,
    labels, decoder targets, full routes or future GPS as model inputs.
    """
    device,books=frozen_model(model,num_roads)
    if not views or len(views)!=len(matches):
        raise ValueError('Aligned nonempty explicit prefix views and matching required')
    pairs=[checked_pair(v,m,num_roads) for v,m in zip(views,matches,strict=True)]
    if len({v.traj_id for v,_,_ in pairs})!=len(pairs):
        raise ValueError('Repeated prefix identity')
    if rule is not None and not isinstance(rule,E5Rule):
        raise ValueError('Explicit expected rule required')
    lower=torch.tensor([mbr['min_lon'],mbr['min_lat']],dtype=torch.float32)
    span=torch.tensor([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']],dtype=torch.float32)
    if not torch.isfinite(lower).all() or not torch.isfinite(span).all() or (span<=0).any():
        raise ValueError('Fixed finite city MBR required')
    result=[dict(traj_id=v.traj_id,view='prefix80',selected_points=len(v.lonlat),
        selected_input_sha256=v.input_sha256,match_status=m['status'],
        status='missing_match_input',input_text=FAILURE_INPUT,codes=None,route=None,
        block_counts=None,block_duration_s=None) for (v,_,_),m in zip(pairs,matches,strict=True)]
    active=[i for i,(_,route,_) in enumerate(pairs) if route is not None]
    if not active:
        for r in result:validate_encoded_row(r,view='prefix80',num_roads=num_roads)
        return result
    lengths=torch.tensor([len(pairs[i][0].lonlat) for i in active],dtype=torch.long)
    x=torch.zeros(len(active),int(lengths.max()),2)
    ids=torch.full(x.shape[:2],-1,dtype=torch.long)
    layouts=[]
    for j,i in enumerate(active):
        v,route,occ=pairs[i];n=len(v.lonlat)
        blocks=layout(route,occ,v.timestamps_s,v.lonlat,rule)
        layouts.append(blocks)
        x[j,:n]=(torch.tensor(v.lonlat.copy(),dtype=torch.float32)-lower)/span
        ids[j,:n]=torch.from_numpy(point_block_ids(blocks,n))
    saved=[b.codebook_hit.detach().clone() for b in books]
    try:
        with torch.autocast(device_type=device.type,enabled=False):
            out=model.encode(x.to(device),lengths.to(device),ids.to(device))
            if not torch.isfinite(out['quant']).all():
                raise ValueError('Nonfinite prefix quantization')
            codes=out['codes'].detach().cpu().numpy()
            owners=out['layout'].owners.detach().cpu().numpy()
        if len(codes)!=sum(b.count>0 for bs in layouts for b in bs):
            raise ValueError('Model changed prefix block support')
        for j,i in enumerate(active):
            blocks=layouts[j];selected=codes[owners==j]
            segments=e5_segments(blocks,selected,num_roads=num_roads)
            result[i].update(status='encoded',route=pairs[i][1].tolist(),codes=selected.tolist(),
                block_counts=[b.count for b in blocks if b.count],
                block_duration_s=[b.duration_s for b in blocks if b.count],
                input_text=serialize_e5(segments,num_roads=num_roads))
    finally:
        for book,hit in zip(books,saved,strict=True):book.codebook_hit.copy_(hit)
    for row in result:validate_encoded_row(row,view='prefix80',num_roads=num_roads)
    return result


def export_e5_chunk(model,payload,*,view,rule,cfg):
    """Capacity-safe original order; retains all failed prefixes in place."""
    if view not in {'full_native','prefix80'}:
        raise ValueError('Explicit supported view required')
    if rule is not None and not isinstance(rule,E5Rule):
        raise ValueError('Explicit expected rule required')
    stats=[]
    if view=='full_native':
        rows=payload
        for row in rows:
            r=row['record'];blocks=layout(r['path'],row['occurrence'],r['time_seq'],r['gps_seq'],rule)
            counts=[b.count for b in blocks if b.count]
            stats.append((len(r['gps_seq']),len(counts),max(counts)))
    else:
        views,matches=payload
        if len(views)!=len(matches):raise ValueError('Prefix batch lengths differ')
        for v,m in zip(views,matches,strict=True):
            v,route,occ=checked_pair(v,m,cfg['num_roads'])
            if route is None:stats.append((0,0,0))
            else:
                blocks=layout(route,occ,v.timestamps_s,v.lonlat,rule)
                counts=[b.count for b in blocks if b.count]
                stats.append((len(v.lonlat),len(counts),max(counts)))
    if not stats:raise ValueError('Nonempty export chunk required')
    result=[]
    for group in inference_groups(stats):
        if view=='prefix80':
            encoded=encode_e5_prefix_batch(model,[views[i] for i in group],[matches[i] for i in group],
                rule=rule,mbr=cfg['mbr'],num_roads=cfg['num_roads'])
        else:
            selected=[rows[i] for i in group]
            if rule is None:
                encoded=encode_native_batch(model,selected,variant='E3-c',mbr=cfg['mbr'],num_roads=cfg['num_roads'])
                for r,raw in zip(encoded,selected,strict=True):
                    original=raw['record']
                    blocks=layout(original['path'],raw['occurrence'],original['time_seq'],original['gps_seq'],None)
                    r['block_duration_s']=[b.duration_s for b in blocks if b.count]
            else:
                encoded=encode_e5_native_batch(model,selected,rule=rule,mbr=cfg['mbr'],num_roads=cfg['num_roads'],view='full_native')
        for row in encoded:validate_encoded_row(row,view=view,num_roads=cfg['num_roads'])
        result.extend(encoded)
    return result
