"""Full-native frozen split adapter. Never usable for prefix/partial-view tasks.

Keeps the original HTP pointwise progress INCREMENTS, including the increment
into each new block, and original longitude/latitude offsets in degrees. Only
the layout is new; no road-local target or per-block cumulative reset is used.
"""
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import sha256
from .h1_sources import verified_rq_source
from .stage2_segments import point_block_ids, road_blocks


class NativeStage2Dataset(Dataset):
    def __init__(self, cache_path, split, *, view, ambiguity_policy='earliest'):
        if view != 'full_native':
            raise ValueError('Native matched caches cannot serve prefix or resampled views')
        if split not in {'train','validation','test'} or ambiguity_policy not in {'earliest','latest'}:
            raise ValueError('Explicit full split and occurrence policy required')
        root = Path(cache_path)
        record = json.loads((root/'run.json').read_text())
        if record.get('status') != 'completed' or record.get('kind') != 'stage2_full_native_alignment_cache':
            raise ValueError('Complete native alignment cache required')
        source = verified_rq_source(record['corpus'])
        if record['source_sha256'] != source['evidence'].hashes:
            raise ValueError('Native cache source chain differs')
        for name, digest in record['output_sha256'].items():
            if sha256(root/name) != digest:
                raise ValueError('Native layout artifact changed: '+name)
        data = source['data'] / f'processed_{split}_traj.pkl'
        source['evidence'].check(data,source['prepared']['output_sha256'][data.name])
        with data.open('rb') as f:
            self.records = pickle.load(f)
        self.indices = source['indices'][split].copy()
        self.offsets = np.load(root/'offsets.npy',mmap_mode='r')
        self.occurrence = np.load(root/(ambiguity_policy+'_occurrence.npy'),mmap_mode='r')
        self.ambiguous = np.load(root/'ambiguous.npy',mmap_mode='r')
        self.route_hashes = np.load(root/'route_sha256.npy',mmap_mode='r')
        self.raw_ids = source['raw'].traj_id.to_numpy()
        validate_native_records(self.records,self.indices,self.raw_ids,self.offsets,self.route_hashes)
        source['evidence'].recheck()
        self.source = source
        self.ambiguity_policy = ambiguity_policy
        self.split = split

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row = int(self.indices[index])
        a,b = int(self.offsets[row]),int(self.offsets[row+1])
        return dict(record=self.records[index],occurrence=self.occurrence[a:b],
            ambiguous=bool(self.ambiguous[row]),raw_row=row)


def route_digest(route):
    import hashlib
    return hashlib.sha256(np.asarray(route,dtype='<i8').tobytes()).hexdigest().encode('ascii')


def validate_native_records(records,indices,raw_ids,offsets,route_hashes):
    if len(records) != len(indices):
        raise ValueError('Prepared records do not cover the complete requested split')
    for record,row in zip(records,indices,strict=True):
        row = int(row); count = int(offsets[row+1]-offsets[row])
        if (record['traj_id'] != int(raw_ids[row]) or len(record['gps_seq']) != count
                or len(record['time_seq']) != count or len(record['percent_dist']) != count
                or np.asarray(record['dxy']).shape != (count,2)
                or route_digest(record['path']) != route_hashes[row]):
            raise ValueError('Prepared trip identity/point support/route changed')


def collate_native(rows, *, variant, mbr, z_score, road_geo, road_geo_lens):
    """Same normalization/targets as original dataloader; preserve all points.

    road_geo is the original fixed-MBR-normalized static network geometry bank.
    The caller must supply the TRAIN-only original z_score, not recompute by block.
    """
    if not rows:
        raise ValueError('Empty native batch')
    records = [r['record'] for r in rows]
    counts = [len(r['gps_seq']) for r in records]
    width = max(counts)
    x = torch.zeros(len(rows),width,2)
    target_p = torch.zeros(len(rows),width)
    target_xy = torch.zeros_like(x)
    block_ids = torch.full((len(rows),width),-1,dtype=torch.long)
    layouts,roads,geos,geo_lens = [],[],[],[]
    lower = torch.tensor([mbr['min_lon'],mbr['min_lat']],dtype=torch.float32)
    span = torch.tensor([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']],dtype=torch.float32)
    mean_xy = torch.tensor([z_score['mean_dx'],z_score['mean_dy']])
    std_xy = torch.tensor([z_score['std_dx'],z_score['std_dy']])
    if (not torch.isfinite(span).all() or torch.any(span<=0) or not torch.isfinite(mean_xy).all()
            or not torch.isfinite(std_xy).all() or torch.any(std_xy<=0)
            or not np.isfinite(z_score['mean_percent_dist']) or not np.isfinite(z_score['std_percent_dist'])
            or z_score['std_percent_dist']<=0):
        raise ValueError('Invalid fixed MBR or TRAIN normalization')
    for i,(row,record,n) in enumerate(zip(rows,records,counts,strict=True)):
        if n<1 or len(row['occurrence'])!=n:
            raise ValueError('Unaligned native observations')
        blocks = road_blocks(record['path'],row['occurrence'],record['time_seq'],variant=variant)
        layouts.append(blocks)
        block_ids[i,:n] = torch.from_numpy(point_block_ids(blocks,n))
        # torch.tensor deliberately copies: no in-place normalization of caches.
        x[i,:n] = (torch.tensor(np.asarray(record['gps_seq']),dtype=torch.float32)-lower)/span
        target_p[i,:n] = (torch.tensor(np.asarray(record['percent_dist']),dtype=torch.float32)
                           - z_score['mean_percent_dist'])/z_score['std_percent_dist']
        target_xy[i,:n] = (torch.tensor(np.asarray(record['dxy']),dtype=torch.float32)-mean_xy)/std_xy
        path = torch.tensor(np.asarray(record['path']),dtype=torch.long)
        if torch.any(path<0) or torch.any(path>=len(road_geo)):
            raise ValueError('Road outside static geometry bank')
        roads.append(path+1); geos.append(road_geo[path]); geo_lens.append(road_geo_lens[path])
    lengths = torch.tensor(counts,dtype=torch.long)
    geo_lens = torch.cat(geo_lens)
    return dict(model_inputs=dict(x=x,lengths=lengths,block_ids=block_ids,
        road_seq=torch.nn.utils.rnn.pad_sequence(roads,batch_first=True),
        road_gps=torch.cat(geos)[:,:int(geo_lens.max())],road_gps_len=geo_lens,
        target_percent=target_p,target_dxy=target_xy),layouts=tuple(layouts),
        traj_ids=tuple(int(r['traj_id']) for r in records),
        ambiguous_trips=tuple(bool(r['ambiguous']) for r in rows))
