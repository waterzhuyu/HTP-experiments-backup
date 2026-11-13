"""Authenticated prefix-only re-encoding, with a shared explicit failure input.

No destination labels, native token caches, decoder targets, or full routes are
accepted. Native length/index/hash remain audit metadata, not model inputs.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from .common import ROOT,sha256
from .h1_sources import SPLITS,verified_rq_source
from .h1_view_sources import _view_batches
from .h1_views import GPSView,encode_view_patterns
from .stage2_codec import SIZES,blocks_to_segments,serialize_segments
from .stage2_matching import load_network
from .stage2_rqvae import Stage2BlockRQVAE
from .stage2_segments import point_block_ids,road_blocks


FAILURE_INPUT = '<match_failed>'
FAILURE_STATUSES = {'unmatched_no_candidate','unmatched_disconnected'}


def checked_pair(view, match, num_roads):
    if not isinstance(view,GPSView) or view.name != 'prefix80':
        raise ValueError('Only an explicit prefix80 GPSView is accepted')
    # Copy/revalidate externally held arrays, as with the original P encoder.
    view=GPSView(view.traj_id,view.name,view.native_length,view.native_indices,view.lonlat,view.timestamps_s)
    if (match.get('view')!=view.name or match.get('traj_id')!=view.traj_id
            or match.get('selected_input_sha256')!=view.input_sha256
            or match.get('selected_points')!=len(view.lonlat)
            or match.get('native_length')!=view.native_length
            or not np.array_equal(match.get('native_indices'),view.native_indices)):
        raise ValueError('Matched result identity or selected view fingerprint differs')
    status=match.get('status')
    if status in FAILURE_STATUSES:
        if match.get('cpath') or (status=='unmatched_no_candidate' and match.get('opath')):
            raise ValueError('Failed matching must not supply a successful route')
        return view,None,None
    if status!='matched':raise ValueError('Unknown matching status; engineering errors are not missing inputs')
    route,observed,occurrence=(np.asarray(match[k]) for k in ['cpath','opath','occurrence'])
    if (route.ndim!=1 or not len(route) or route.dtype.kind not in 'iu'
            or np.any(route<0) or np.any(route>=num_roads)
            or observed.shape!=(len(view.lonlat),) or observed.dtype.kind not in 'iu'
            or occurrence.shape!=observed.shape or occurrence.dtype.kind not in 'iu'
            or np.any(occurrence<0) or np.any(occurrence>=len(route))
            or np.any(np.diff(occurrence)<0) or occurrence[0]!=0 or occurrence[-1]!=len(route)-1
            or not np.array_equal(route[occurrence],observed)):
        raise ValueError('Invalid selected-view route occurrence alignment')
    return view,route.astype(np.int64),occurrence.astype(np.int64)


def prepare_prefix_batch(views,matches,*,variant,mbr,num_roads):
    if variant not in {'E3-a','E3-b','E3-c'} or len(views)!=len(matches) or not views:
        raise ValueError('Aligned nonempty E3 view/matching batch required')
    if type(num_roads) is not int or num_roads<1:raise ValueError('Static road vocabulary required')
    lower=torch.tensor([mbr['min_lon'],mbr['min_lat']],dtype=torch.float32)
    span=torch.tensor([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']],dtype=torch.float32)
    if not torch.isfinite(lower).all() or not torch.isfinite(span).all() or torch.any(span<=0):
        raise ValueError('Fixed finite city MBR required')
    pairs=[checked_pair(v,m,num_roads) for v,m in zip(views,matches,strict=True)]
    if len(set(v.traj_id for v,_,_ in pairs))!=len(pairs):raise ValueError('Duplicate prefix trip identity')
    active=[i for i,(_,route,_) in enumerate(pairs) if route is not None]
    lengths=torch.tensor([len(pairs[i][0].lonlat) for i in active],dtype=torch.long)
    width=int(lengths.max()) if active else 0
    x=torch.zeros(len(active),width,2);block_ids=torch.full((len(active),width),-1,dtype=torch.long)
    layouts=[]
    for row,i in enumerate(active):
        view,route,occurrence=pairs[i];n=len(view.lonlat)
        x[row,:n]=(torch.tensor(view.lonlat.copy(),dtype=torch.float32)-lower)/span
        if variant!='E3-a':
            blocks=road_blocks(route,occurrence,view.timestamps_s,variant=variant)
            layouts.append(blocks);block_ids[row,:n]=torch.from_numpy(point_block_ids(blocks,n))
    return dict(pairs=pairs,active=active,layouts=layouts,model_inputs=dict(x=x,lengths=lengths,block_ids=block_ids))


def encode_prefix_batch(model,views,matches,*,variant,mbr,num_roads):
    """Frozen FP32 inference only. Failed matching produces the same marker for a/b/c.

    E3-a uses the original three stride2 GPS encoder on this selected view;
    E3-b/c use the entire selected view's newly matched occurrence blocks. The
    open last block is re-encoded, never sliced out of full-trajectory codes.
    No GPS decoder is called and no optimizer exists in this interface.
    """
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('All modules must be frozen and in eval mode')
    base=model.backbone if isinstance(model,Stage2BlockRQVAE) else model
    if base.road_emb.num_embeddings!=num_roads+1:
        raise ValueError('Model and matching road vocabularies differ')
    if (variant=='E3-a')==isinstance(model,Stage2BlockRQVAE):
        raise ValueError('E3-a needs original RQVAE; E3-b/c need the block adapter')
    params=list(base.parameters())
    if not params or any(p.dtype!=torch.float32 or p.device!=params[0].device for p in params):
        raise ValueError('Frozen FP32 parameters on one explicit device required')
    device=params[0].device
    if device.type not in {'cpu','cuda'}:raise ValueError('Explicit CPU/CUDA device required')
    books=list(base.rq_quant.codebooks)
    if len(books)!=4 or any(tuple(b.codebook.weight.shape)!=(n,64) for b,n in zip(books,SIZES,strict=True)):
        raise ValueError('Original four RQ codebooks are required')
    batch=prepare_prefix_batch(views,matches,variant=variant,mbr=mbr,num_roads=num_roads)
    result=[dict(traj_id=v.traj_id,view=v.name,selected_input_sha256=v.input_sha256,
        match_status=m['status'],status='missing_match_input',input_text=FAILURE_INPUT,
        codes=None,route=None,selected_points=len(v.lonlat)) for v,m in zip(views,matches,strict=True)]
    if not batch['active']:return result
    active_views=[batch['pairs'][i][0] for i in batch['active']]
    if variant=='E3-a':
        encoded=encode_view_patterns(base,active_views,mbr,batch_size=len(active_views))
        for i,row in zip(batch['active'],encoded,strict=True):
            result[i].update(status='encoded',input_text=None,codes=row['codes'].tolist(),
                route=batch['pairs'][i][1].tolist(),length_bits=row['length_bits'].tolist(),
                layout='Original global encoder on selected GPS; legacy serializer remains separate')
        return result
    hits=[b.codebook_hit.detach().clone() for b in books]
    try:
        with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):
            output=model.encode(**{k:v.to(device) for k,v in batch['model_inputs'].items()})
            if not torch.isfinite(output['quant']).all():raise ValueError('Nonfinite prefix quantization')
            codes=output['codes'].detach().cpu().numpy()
            owners=output['layout'].owners.detach().cpu().numpy()
        if len(codes)!=sum(sum(b.count>0 for b in blocks) for blocks in batch['layouts']):
            raise ValueError('Encoder changed selected nonempty block population')
        for row,i in enumerate(batch['active']):
            selected=codes[owners==row]
            segments=blocks_to_segments(batch['layouts'][row],selected,variant=variant,num_roads=num_roads)
            result[i].update(status='encoded',codes=selected.tolist(),route=batch['pairs'][i][1].tolist(),
                input_text=serialize_segments(segments,variant=variant,num_roads=num_roads),
                block_counts=[b.count for b in batch['layouts'][row] if b.count],
                layout='Selected-view matched occurrence blocks; no future GPS or decoder targets')
    finally:
        for book,saved in zip(books,hits,strict=True):book.codebook_hit.copy_(saved)
    return result


def verified_prefix_batches(corpus_path, matching_path, split):
    """Yield only a COMPLETE authenticated matching run, exhausting one full split.

    A consumer must exhaust the iterator and check its own output coverage before
    marking its result complete. A running matching directory is never accepted.
    """
    if split not in SPLITS:raise ValueError('Unknown frozen split')
    root=Path(matching_path).resolve();r=json.loads((root/'run.json').read_text())
    if (r.get('kind')!='stage2_matching_full-prefix' or r.get('status')!='completed'
            or r.get('view')!='prefix80' or r.get('seed')!=42 or r.get('batch_size')!=2048):
        raise ValueError('A completed full prefix80 matching run is required')
    source=verified_rq_source(corpus_path)
    if r['city']!=source['city'] or r['counts']!=source['counts']:raise ValueError('Matching source city/population differs')
    for path,digest in source['evidence'].hashes.items():
        if r['source_sha256'].get(path)!=digest:raise ValueError('Matching raw data/source chain differs')
    for path,digest in r['source_code_sha256'].items():
        if sha256(ROOT/path)!=digest:raise ValueError('Matching implementation changed since extraction')
    network=load_network(r['network_path'])
    if sha256(network['path']/'run.json')!=r['network_manifest_sha256']:raise ValueError('Matching static network changed')
    manifest_sha=sha256(root/'run.json');meta=r['splits'][split];expected=source['ids'][split]
    if (meta['status']!='completed' or not meta['unique_full_coverage'] or meta['samples']!=len(expected)
            or len(meta['chunks'])!=math.ceil(len(expected)/2048)):
        raise ValueError('Incomplete declared matching split')
    seen=set();statuses={};count=0
    for index,views in enumerate(_view_batches(source,split,'prefix80',2048)):
        chunk=meta['chunks'][index];path=root/split/f'chunk_{index:06d}'
        if Path(chunk['path']).resolve()!=path or sha256(path/'run.json')!=chunk['manifest_sha256']:
            raise ValueError('Matching chunk path/fingerprint differs')
        c=json.loads((path/'run.json').read_text())
        if (c['status']!='completed' or c['rows']!=len(views) or c['omp'] is not False
                or c['source_view_fingerprints']!=[v.input_sha256 for v in views]
                or sha256(path/'input.csv')!=c['input_sha256']):
            raise ValueError('Matching chunk does not cover selected GPS views exactly')
        for name,digest in c['output_sha256'].items():
            if sha256(path/name)!=digest:raise ValueError('Matching output changed: '+name)
        matches=[json.loads(line) for line in (path/'matches.jsonl').read_text().splitlines()]
        if len(matches)!=len(views):raise ValueError('Matching chunk row count differs')
        for view,match in zip(views,matches,strict=True):
            checked_pair(view,match,len(network['lengths']))
            if view.traj_id in seen:raise ValueError('Repeated prefix sample')
            seen.add(view.traj_id);statuses[match['status']]=statuses.get(match['status'],0)+1
        count+=len(views)
        yield views,matches
    if count!=len(expected) or seen!=set(expected.tolist()) or statuses!=meta['statuses']:
        raise ValueError('Prefix matching full-coverage audit failed')
    source['evidence'].recheck()
    if sha256(root/'run.json')!=manifest_sha:raise ValueError('Matching manifest changed during encoding')
