"""Real full-native E3-b/c encoder-only inference, without decoder targets."""
import numpy as np
import torch

from .stage2_codec import SIZES,blocks_to_segments,serialize_segments
from .stage2_rqvae import Stage2BlockRQVAE
from .stage2_segments import point_block_ids,road_blocks


def encode_native_batch(model,rows,*,variant,mbr,num_roads):
    if not isinstance(model,Stage2BlockRQVAE) or variant not in {'E3-b','E3-c'} or not rows:
        raise ValueError('Nonempty native batch and new block tokenizer required')
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen eval tokenizer required')
    params=list(model.parameters());device=params[0].device
    if (device.type not in {'cpu','cuda'} or any(p.dtype!=torch.float32 or p.device!=device for p in params)
            or model.backbone.road_emb.num_embeddings!=num_roads+1):
        raise ValueError('Consistent frozen FP32 model and static road vocabulary required')
    books=list(model.backbone.rq_quant.codebooks)
    if len(books)!=4 or any(tuple(b.codebook.weight.shape)!=(n,64) for b,n in zip(books,SIZES,strict=True)):
        raise ValueError('Original four RQ codebooks required')
    records=[r['record'] for r in rows];ids=[int(r['traj_id']) for r in records]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate native trip identity')
    lengths=torch.tensor([len(r['gps_seq']) for r in records],dtype=torch.long)
    if torch.any(lengths<1):raise ValueError('Nonempty native observations required')
    lower=torch.tensor([mbr['min_lon'],mbr['min_lat']],dtype=torch.float32)
    span=torch.tensor([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']],dtype=torch.float32)
    if not torch.isfinite(lower).all() or not torch.isfinite(span).all() or torch.any(span<=0):
        raise ValueError('Finite original fixed MBR required')
    x=torch.zeros(len(rows),int(lengths.max()),2);block_ids=torch.full(x.shape[:2],-1,dtype=torch.long)
    layouts=[]
    for i,(row,record,n) in enumerate(zip(rows,records,lengths.tolist(),strict=True)):
        gps=np.asarray(record['gps_seq']);route=np.asarray(record['path'])
        if (gps.shape!=(n,2) or not np.isfinite(gps).all() or route.ndim!=1
                or route.dtype.kind not in 'iu' or np.any(route<0) or np.any(route>=num_roads)):
            raise ValueError('Invalid full-native GPS/road sequence')
        blocks=road_blocks(route,row['occurrence'],record['time_seq'],variant=variant)
        layouts.append(blocks);block_ids[i,:n]=torch.from_numpy(point_block_ids(blocks,n))
        x[i,:n]=(torch.tensor(gps,dtype=torch.float32)-lower)/span
    hits=[b.codebook_hit.detach().clone() for b in books]
    try:
        with torch.no_grad(),torch.autocast(device_type=device.type,enabled=False):
            encoded=model.encode(x.to(device),lengths.to(device),block_ids.to(device))
            if not torch.isfinite(encoded['quant']).all():raise ValueError('Nonfinite native RQ encoding')
            codes=encoded['codes'].detach().cpu().numpy();owners=encoded['layout'].owners.detach().cpu().numpy()
        if len(codes)!=sum(sum(b.count>0 for b in layout) for layout in layouts):
            raise ValueError('Native code count differs from point support')
        result=[]
        for i,(record,layout,n) in enumerate(zip(records,layouts,lengths.tolist(),strict=True)):
            selected=codes[owners==i];segments=blocks_to_segments(layout,selected,variant=variant,num_roads=num_roads)
            result.append(dict(traj_id=ids[i],view='full_native',status='encoded',route=np.asarray(record['path']).tolist(),
                selected_points=n,codes=selected.tolist(),block_counts=[b.count for b in layout if b.count],
                input_text=serialize_segments(segments,variant=variant,num_roads=num_roads)))
    finally:
        for book,saved in zip(books,hits,strict=True):book.codebook_hit.copy_(saved)
    return result
