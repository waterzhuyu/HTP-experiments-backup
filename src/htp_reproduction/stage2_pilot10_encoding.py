"""Selected-trip E3 encoding adapters. No fitting, TEST, or full-weight reuse."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .common import ROOT
from .h1_views import make_gps_view
from .stage234_pilot10 import SPLITS, PilotNativeDataset
from .stage2_codec import SIZES, parse_segments
from .stage2_encode_run import inference_groups
from .stage2_native_encode import encode_native_batch
from .stage2_prefix import checked_pair, encode_prefix_batch, FAILURE_INPUT
from .stage2_rqvae import Stage2BlockRQVAE
from .stage2_segments import road_blocks, duration_code
from .stage2_text import legacy_answer, length_bits, observed_prefix_text, validate_codes


def selected_views(path, ids, raw_rows):
    """Read only geometry/time columns; materialize only selected TRAIN/VAL trips.

    Arrow may physically read unselected rows within a batch. They are never
    converted to GPSView, fitted, encoded, or written to the pilot artifact.
    Yield canonical manifest order, independent of parquet row order.
    """
    ids=np.asarray(ids);raw_rows=np.asarray(raw_rows)
    if (ids.ndim!=1 or raw_rows.shape!=ids.shape or ids.dtype.kind not in 'iu'
            or raw_rows.dtype.kind not in 'iu' or not len(ids)
            or np.any(ids<0) or np.any(raw_rows<0) or len(set(ids.tolist()))!=len(ids)
            or len(set(raw_rows.tolist()))!=len(ids)):
        raise ValueError('Unique aligned selected IDs and raw row positions required')
    wanted=dict(zip(raw_rows.tolist(),ids.tolist(),strict=True));found={};offset=0
    parquet=pq.ParquetFile(path);positions=np.sort(raw_rows)
    for group in range(parquet.num_row_groups):
        size=parquet.metadata.row_group(group).num_rows
        left,right=np.searchsorted(positions,[offset,offset+size])
        if left==right:
            offset+=size;continue
        batch_offset=offset
        for batch in parquet.iter_batches(batch_size=2048,row_groups=[group],columns=['traj_id','geometry','time']):
            for i in range(batch.num_rows):
                expected=wanted.get(batch_offset+i)
                if expected is None:continue
                actual=batch.column('traj_id')[i].as_py()
                if type(actual) is not int or actual!=expected:raise ValueError('Selected parquet identity differs')
                found[actual]=make_gps_view(actual,batch.column('geometry')[i].as_py(),
                                           batch.column('time')[i].as_py(),view='prefix80')
            batch_offset+=batch.num_rows
        if batch_offset!=offset+size:raise ValueError('Parquet row-group size changed')
        offset+=size
    if set(found)!=set(ids.tolist()):raise ValueError('Selected raw rows missing')
    for trip in ids.tolist():yield found.pop(trip)


def selected_matches(path,source,split):
    """SHA-pin reused matching TRAIN/VAL shards; retain selected failures exactly.

    The old root manifest includes TEST metadata. TEST shard files are not read.
    No FMM rerun, full-route crop, learned model, or old token cache is consumed.
    """
    if split not in SPLITS:raise ValueError('Pilot matching forbids TEST')
    path=Path(path).resolve();e=source['evidence'];r=e.record(path/'run.json')
    if (r.get('kind')!='stage2_matching_full-prefix' or r.get('status')!='completed'
            or r.get('view')!='prefix80' or r.get('seed')!=42 or r.get('batch_size')!=2048
            or r.get('city')!=source['city'] or r.get('counts')!=source['parent_counts']):
        raise ValueError('Completed matching-city parent prefix source required')
    for name,digest in r['source_sha256'].items():
        previous=e.hashes.get(str(Path(name).resolve()))
        if previous is not None and previous!=digest:raise ValueError('Matching differs from caller data chain')
        e.check(name,digest)
    for name,digest in r['source_code_sha256'].items():e.check(ROOT/name,digest)
    network=Path(r['network_path']).resolve();e.check(network/'run.json',r['network_manifest_sha256'])
    net=e.record(network/'run.json')
    if net.get('kind')!='stage2_static_matching_network' or net.get('status')!='completed':
        raise ValueError('Completed static matching network required')
    for name,digest in net['source_sha256'].items():e.check(name,digest)
    for name,digest in net['output_sha256'].items():e.check(network/name,digest)
    m=r['splits'][split];n=source['parent_counts'][split]
    if (m.get('status')!='completed' or m.get('unique_full_coverage') is not True
            or m.get('samples')!=n or len(m['chunks'])!=math.ceil(n/2048)):
        raise ValueError('Parent matching split coverage differs')
    expected=set(source['ids'][split].tolist());found={};all_seen=set();statuses={}
    for i,chunk in enumerate(m['chunks']):
        directory=path/split/f'chunk_{i:06d}'
        if Path(chunk['path']).resolve()!=directory:raise ValueError('Unexpected matching shard path')
        e.check(directory/'run.json',chunk['manifest_sha256']);c=e.record(directory/'run.json')
        if c.get('status')!='completed' or c.get('rows')!=min(2048,n-i*2048) or c.get('omp') is not False:
            raise ValueError('Matching shard completion differs')
        e.check(directory/'input.csv',c['input_sha256'])
        for name,digest in c['output_sha256'].items():
            child=(directory/name).resolve()
            if child.parent!=directory:raise ValueError('Matching output escaped shard')
            e.check(child,digest)
        if 'matches.jsonl' not in c['output_sha256']:raise ValueError('Missing matching identities')
        rows=[json.loads(line) for line in (directory/'matches.jsonl').read_text().splitlines()]
        if len(rows)!=c['rows']:raise ValueError('Matching row count differs')
        for row in rows:
            trip=row.get('traj_id');status=row.get('status')
            if type(trip) is not int or trip<0 or trip in all_seen:raise ValueError('Repeated matching identity')
            if status not in {'matched','unmatched_no_candidate','unmatched_disconnected'}:
                raise ValueError('Unknown matching status')
            all_seen.add(trip);statuses[status]=statuses.get(status,0)+1
            if trip in expected:found[trip]=row
    if len(all_seen)!=n or statuses!=m['statuses'] or set(found)!=expected:
        raise ValueError('Parent or selected matching population incomplete')
    return found


def input_batches(source,split,*,view,matching=None):
    if split not in SPLITS or view not in {'full_native','prefix80'}:
        raise ValueError('Only pilot TRAIN/VAL and explicit native/prefix view allowed')
    e=source['evidence'];ids=source['ids'][split].tolist()
    if view=='full_native':
        cache=ROOT/f'artifacts/stage2_native/{source["city"]}_20261114_attempt1'
        record=e.record(cache/'run.json')
        for name,digest in record['output_sha256'].items():e.check(cache/name,digest)
        dataset=PilotNativeDataset(source['city'],source['population_manifest'],split)
        for name,digest in dataset.source['evidence'].hashes.items():e.check(name,digest)
        if len(dataset)!=len(ids):raise ValueError('Pilot native population differs')
        for start in range(0,len(ids),2048):
            rows=[dataset[i] for i in range(start,min(start+2048,len(ids)))]
            if [int(r['record']['traj_id']) for r in rows]!=ids[start:start+2048]:
                raise ValueError('Native canonical identity differs')
            yield rows
    else:
        if matching is None:raise ValueError('Explicit independent prefix matching required')
        matches=selected_matches(matching,source,split)
        path=source['data']/'traj.parquet'
        e.check(path,source['prepared']['source_sha256']['traj.parquet'])
        pending=[]
        for v in selected_views(path,source['ids'][split],source['indices'][split]):
            checked_pair(v,matches[v.traj_id],source['cfg']['num_roads']);pending.append(v)
            if len(pending)==2048:
                yield pending,[matches[v.traj_id] for v in pending];pending=[]
        if pending:yield pending,[matches[v.traj_id] for v in pending]


def input_contract(payload,*,view,variant,num_roads):
    """Rebuild input identity/support independently of exported codes and text."""
    if variant not in {'E3-a','E3-b','E3-c'} or view not in {'full_native','prefix80'}:
        raise ValueError('Explicit E3 variant and observed view required')
    if view=='prefix80':
        v,m=payload;v,route,occ=checked_pair(v,m,num_roads)
        r=dict(traj_id=v.traj_id,view=view,selected_points=len(v.lonlat),
               selected_input_sha256=v.input_sha256,match_status=m['status'])
        if route is None:
            return dict(**r,status='missing_match_input',input_text=FAILURE_INPUT,codes=None,route=None,
                        block_counts=None,block_duration_s=None,length_bits=None)
        times=v.timestamps_s;gps=v.lonlat
    else:
        record=payload['record'];gps=np.asarray(record['gps_seq']);times=np.asarray(record['time_seq'])
        route=np.asarray(record['path']);occ=np.asarray(payload['occurrence']);trip=int(record['traj_id'])
        if (gps.ndim!=2 or gps.shape[1]!=2 or not len(gps) or not np.isfinite(gps).all()
                or times.shape!=(len(gps),) or not np.isfinite(times).all() or np.any(np.diff(times)<0)
                or route.ndim!=1 or not len(route) or route.dtype.kind not in 'iu'
                or np.any(route<0) or np.any(route>=num_roads)):
            raise ValueError('Finite native GPS/time and original road route required')
        # Check occurrence even for E3-a, which does not feed it to its encoder.
        road_blocks(route,occ,times,variant='E3-c')
        if len(occ)!=len(gps):raise ValueError('Native point support differs')
        digest=hashlib.sha256(json.dumps([trip,view],separators=(',',':')).encode())
        for a,dtype in [(gps,'<f8'),(times,'<f8'),(route,'<i8'),(occ,'<i8')]:
            a=np.asarray(a,dtype=dtype);digest.update(np.asarray(a.shape,dtype='<i8').tobytes());digest.update(a.tobytes())
        r=dict(traj_id=trip,view=view,selected_points=len(gps),selected_input_sha256=digest.hexdigest())
    r.update(status='encoded',route=route.tolist())
    if variant=='E3-a':r.update(length_bits=length_bits(len(gps)),block_counts=None,block_duration_s=None)
    else:
        blocks=road_blocks(route,occ,times,variant=variant)
        r.update(length_bits=None,block_counts=[b.count for b in blocks if b.count],
                 block_duration_s=[b.duration_s for b in blocks if b.count])
    return r


def validate_row(row,*,view,variant,num_roads):
    if (view not in {'full_native','prefix80'} or variant not in {'E3-a','E3-b','E3-c'}
            or row.get('view')!=view or type(row.get('traj_id')) is not int or row['traj_id']<0
            or type(row.get('selected_points')) is not int or row['selected_points']<1):
        raise ValueError('Invalid encoded identity/view/support')
    digest=row.get('selected_input_sha256','')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Observed-input SHA required')
    if row.get('status')=='missing_match_input':
        if (view!='prefix80' or row.get('match_status') not in {'unmatched_no_candidate','unmatched_disconnected'}
                or row.get('input_text')!=FAILURE_INPUT
                or any(row.get(k) is not None for k in ['codes','route','block_counts','block_duration_s','length_bits'])):
            raise ValueError('Failed prefix must retain explicit missing-input representation')
        return
    if row.get('status')!='encoded' or (view=='prefix80' and row.get('match_status')!='matched'):
        raise ValueError('Engineering exceptions are not model/matching failures')
    route=row.get('route')
    if not isinstance(route,list) or not route or any(type(x) is not int or not 0<=x<num_roads for x in route):
        raise ValueError('Explicit original road occurrences required')
    raw_codes=row.get('codes')
    if (not isinstance(raw_codes,list) or any(not isinstance(c,list) or len(c)!=4
            or any(type(x) is not int for x in c) for c in raw_codes)):
        raise ValueError('Exact integer code arrays required')
    codes=validate_codes(raw_codes)
    if variant=='E3-a':
        if (not isinstance(row.get('length_bits'),list) or any(type(b) is not int for b in row['length_bits'])
                or row.get('length_bits')!=length_bits(row['selected_points'])
                or len(codes)!=(row['selected_points']+7)//8
                or row.get('block_counts') is not None or row.get('block_duration_s') is not None):
            raise ValueError('Legacy stride/parity support differs')
        text=(observed_prefix_text(row,variant=variant,num_roads=num_roads) if view=='prefix80'
              else legacy_answer(codes,row['length_bits']))
        if row['input_text']!=text:raise ValueError('Legacy codes/text differ')
    else:
        counts=row.get('block_counts');durations=row.get('block_duration_s')
        if (row.get('length_bits') is not None or not isinstance(counts,list) or len(counts)!=len(codes)
                or any(type(x) is not int or x<1 for x in counts) or sum(counts)!=row['selected_points']
                or not isinstance(durations,list) or len(durations)!=len(counts)
                or any(type(x) not in (int,float) or not np.isfinite(x) or x<0 for x in durations)):
            raise ValueError('Block point/time support differs')
        segments=parse_segments(row['input_text'],variant=variant,num_roads=num_roads,given_route=route)
        units=[u for s in segments for u in s.units]
        expected=counts if variant=='E3-b' else [duration_code(d) for d in durations]
        if [list(u.code) for u in units]!=codes.tolist() or [u.length for u in units]!=expected:
            raise ValueError('Code/support arrays differ from serialized grammar')


@torch.no_grad()
def legacy_native(model,payload,*,mbr,num_roads):
    """Real native E3-a encoder/RQ forward, never reused full-trained codes."""
    if isinstance(model,Stage2BlockRQVAE):raise ValueError('E3-a requires original RQVAE')
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen eval model required')
    params=list(model.parameters())
    if not params or any(p.device.type!='cpu' or p.dtype!=torch.float32 for p in params):
        raise ValueError('CPU FP32 encoding required')
    if model.road_emb.num_embeddings!=num_roads+1:raise ValueError('Road vocabulary differs')
    books=list(model.rq_quant.codebooks)
    if len(books)!=4 or any(tuple(b.codebook.weight.shape)!=(n,64) for b,n in zip(books,SIZES,strict=True)):
        raise ValueError('Original four residual codebooks required')
    gps=np.asarray(payload['record']['gps_seq']);n=len(gps)
    x=torch.tensor(gps,dtype=torch.float32)
    for j,name in enumerate(['lon','lat']):
        lo=mbr['min_'+name];span=mbr['max_'+name]-lo
        if not np.isfinite(lo) or not np.isfinite(span) or span<=0:raise ValueError('Finite fixed MBR required')
        x[:,j]=(x[:,j]-lo)/span
    hits=[b.codebook_hit.clone() for b in books]
    try:
        with torch.autocast('cpu',enabled=False):
            encoded,lengths,bits,mask=model.encoder(x[None],torch.tensor([n]))
            quant,codes,_,_=model.rq_quant(model.rq_pre_quant_linear(encoded[mask]))
            if (lengths.tolist()!=[(n+7)//8] or mask.sum().item()!=(n+7)//8
                    or codes.shape!=((n+7)//8,4) or not torch.isfinite(quant).all()
                    or [int(b.item()) for b in bits]!=length_bits(n)):
                raise ValueError('Original stride3 RQ support differs')
        return codes.cpu().tolist()
    finally:
        for b,h in zip(books,hits,strict=True):b.codebook_hit.copy_(h)


def export_chunk(model,payload,*,view,variant,cfg):
    """CPU batch1 in canonical ID order; capacity failures never drop trips."""
    if any(p.device.type!='cpu' or p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError('Pilot export supports frozen CPU FP32 only')
    items=payload if view=='full_native' else list(zip(*payload,strict=True))
    if not items:raise ValueError('Empty encoding shard')
    result=[]
    for item in items:
        contract=input_contract(item,view=view,variant=variant,num_roads=cfg['num_roads'])
        if contract['status']=='missing_match_input':row=contract
        else:
            n=contract['selected_points'];counts=contract['block_counts'] or [n]
            inference_groups([(n,len(counts),max(counts))])
            if view=='full_native' and variant=='E3-a':
                codes=legacy_native(model,item,mbr=cfg['mbr'],num_roads=cfg['num_roads'])
                row=dict(codes=codes,input_text=legacy_answer(codes,contract['length_bits']))
            elif view=='full_native':
                row=encode_native_batch(model,[item],variant=variant,mbr=cfg['mbr'],num_roads=cfg['num_roads'])[0]
            else:
                v,m=item
                row=encode_prefix_batch(model,[v],[m],variant=variant,mbr=cfg['mbr'],num_roads=cfg['num_roads'])[0]
                row['input_text']=observed_prefix_text(row,variant=variant,num_roads=cfg['num_roads'])
            row.update(contract)
        validate_row(row,view=view,variant=variant,num_roads=cfg['num_roads']);result.append(row)
    return result
