"""Export frozen START representations for canonical TRAIN road occurrences."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from . import stage3_e4_start_pilot10_data as data
from . import stage3_e4_start_pilot10_teacher as teacher
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e4_start_pilot10_frozen_features'
BATCH = 64
WIDTH = teacher.MODEL['d_model']
IDENTITY_FIELDS = ('road_ids', 'entry_seconds', 'point_start', 'point_stop')


class FrozenNodeTable(nn.Module):
    """Cache the upstream GAT table once in eval mode, preserving attention arithmetic."""
    def __init__(self, nodes):
        super().__init__()
        self.register_buffer('nodes', nodes)

    def forward(self, node_features, edge_index_input, edge_prob_input, x):
        return self.nodes[x]


def bind(a,e):
    receipt_path = a.teacher/'run.json'
    e.check(receipt_path,a.teacher_sha256)
    fitted = e.record(receipt_path)
    full = a.mode=='full'
    expected = dict(kind=teacher.KIND,status='completed',mode=a.mode,city=a.city,seed=data.SEED,
                    data_fraction=.1,policy=POLICY,test_dispatch_allowed=False,no_validation_fitting=True,
                    config=teacher.CONFIG,model=teacher.MODEL,upstream_revision=data.START_REVISION,
                    release_for_distillation=full,frozen_for_downstream=True)
    for k,v in expected.items():
        if fitted.get(k)!=v:
            raise ValueError('Teacher release contract differs: '+k)
    verify_code(fitted,e,sources=code_paths(teacher.__file__))
    source = SimpleNamespace(city=a.city,inputs=owned(Path(fitted['inputs'])),inputs_sha256=fitted['inputs_sha256'])
    inputs,train,graph = teacher.load_data(source,e)
    n = len(train['traj_ids'])
    updates = math.ceil(n/teacher.CONFIG['batch_size'])*teacher.CONFIG['epochs']
    planned_epochs = teacher.CONFIG['epochs'] if full else 1
    training_visits = n if full else 2
    if (fitted['train_rows']!=n or fitted['optimizer_steps']!=(updates if full else 1)
            or len(fitted['epochs'])!=planned_epochs or any(
                line['epoch']!=i or line['train_visits']!=training_visits
                or not math.isfinite(line['mean_loss'])
                for i,line in enumerate(fitted['epochs'],start=1))):
        raise ValueError('Teacher was not fitted with the expected TRAIN visit budget')
    if full:
        e.check(a.teacher/'training_state.pt',fitted['training_state_sha256'])
    weights = a.teacher/'teacher_weights.pt'
    if fitted['weights']!=str(weights):
        raise ValueError('Teacher weight file outside its run directory')
    e.check(weights,fitted['teacher_weights_sha256'])
    return fitted,inputs,train,graph,weights


def view_for_indices(train,idx,city,device):
    spans = [slice(*train['offsets'][i:i+2]) for i in idx]
    roads = [train['road_ids'][s] for s in spans]
    times = [train['entry_seconds'][s] for s in spans]
    return spans,teacher.make_view(roads,times,city,device)


@torch.inference_mode()
def export(a,out,r,fitted,receipt,train,graph_data,weights,device):
    model = teacher.model_from_source(receipt,device)
    state = torch.load(weights,weights_only=True,map_location='cpu')
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Teacher weights must be finite')
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False)
    del state
    graph = teacher.graph_on_device(graph_data,device)
    lengths = np.diff(train['offsets'])
    if a.mode=='full':
        indices = np.arange(len(lengths))
    else:
        indices = np.sort(np.argsort(-lengths,kind='stable')[:2])
    n = len(indices)
    offsets = np.concatenate(([0],np.cumsum(lengths[indices])))
    occurrences = int(offsets[-1])
    first_indices = indices[:min(2,n)]
    _,first_view = view_for_indices(train,first_indices,a.city,device)
    unfused = teacher.encode(model,first_view,graph)
    layer = model.bert.embedding.token_embedding
    g,_,_ = layer.gat_net((graph['node_features'],graph['edge_index'],graph['loc_trans_prob']))
    model.bert.embedding.token_embedding = FrozenNodeTable(g)
    recomputed = teacher.encode(model,first_view,graph)
    torch.testing.assert_close(unfused,recomputed,rtol=1e-4,atol=2e-5)
    r.update(rows=n,road_occurrences=occurrences,
             cached_gat_max_abs_delta=float((unfused-recomputed).abs().max().item()),processed_rows=0)
    del unfused,recomputed
    road_out = np.lib.format.open_memmap(out/'road_states.npy',mode='w+',dtype=np.float16,shape=(occurrences,WIDTH))
    cls_out = np.lib.format.open_memmap(out/'trip_cls.npy',mode='w+',dtype=np.float16,shape=(n,WIDTH))
    identity = {k:np.empty(occurrences,dtype=train[k].dtype) for k in IDENTITY_FIELDS}
    for start in range(0,n,BATCH):
        stop = min(start+BATCH,n)
        spans,view = view_for_indices(train,indices[start:stop],a.city,device)
        hidden = teacher.encode(model,view,graph)
        road = hidden[:,1:][view[1][:,1:]].to(dtype=torch.float16).cpu().numpy()
        pooled = hidden[:,0].to(dtype=torch.float16).cpu().numpy()
        lo,hi = offsets[start],offsets[stop]
        if (road.shape!=(hi-lo,WIDTH) or pooled.shape!=(stop-start,WIDTH)
                or not np.isfinite(road).all() or not np.isfinite(pooled).all()):
            raise ValueError('Each native road occurrence requires one finite vector')
        road_out[lo:hi] = road
        cls_out[start:stop] = pooled
        for key in IDENTITY_FIELDS:
            identity[key][lo:hi] = np.concatenate([train[key][s] for s in spans])
        r['processed_rows'] = stop
        if stop%4096==0 or stop==n:
            dump_json(out/'run.json',r)
    road_out.flush()
    cls_out.flush()
    del road_out,cls_out
    with (out/'identity.npz').open('xb') as f:
        np.savez(f,traj_ids=train['traj_ids'][indices],offsets=offsets,**identity)
    r.update(upstream_revision=fitted['upstream_revision'],teacher_weights_sha256=fitted['teacher_weights_sha256'],
             inputs_sha256=fitted['inputs_sha256'],population_manifest=fitted['population_manifest'],
             release_for_distillation=a.mode=='full',output_dtype='float16',teacher_forward_dtype='float32',
             output_sha256={name:sha256(out/name) for name in ('road_states.npy','trip_cls.npy','identity.npz')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=data.TZ,required=True)
    p.add_argument('--mode',choices=('engineering','full'),required=True)
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--teacher-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int)
    a = p.parse_args()
    gpu = a.gpu is not None
    if (gpu and (a.gpu<0 or a.mode!='full')
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=(str(a.gpu) if gpu else '')):
        p.error('Export must explicitly expose CPU or one idle GPU, engineering only uses CPU')
    a.teacher,out = owned(a.teacher),owned(a.output)
    git = revision()
    torch.set_num_threads(2 if gpu else 1)
    hashes = {p:sha256(ROOT/p) for p in code_paths(__file__)}
    out.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    e = Evidence()
    r = dict(kind=KIND,status='running',mode=a.mode,city=a.city,seed=data.SEED,git_revision=git,policy=POLICY,
             data_fraction=.1,split='train',device='cpu',gpu=a.gpu,teacher=str(a.teacher),teacher_sha256=a.teacher_sha256,
             test_dispatch_allowed=False,labels_read=False,source_code_sha256=hashes,
             support='full native routes; unaugmented; no labels or VAL rows read; one vector per occurrence including zero-point ones',
             batch_size=BATCH,feature_layer='last START BERT hidden state before pooling, 256 dimensions',
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(out/'run.json',r)
    try:
        inputs = bind(a,e)
        if gpu:
            with claim_gpus([a.gpu]):
                r['launch_idle_recheck'] = idle_unreserved(a.gpu)
                torch.cuda.set_device(0)
                r['device'] = torch.cuda.get_device_name(0)
                r['_gpu_clock'] = time.monotonic()
                export(a,out,r,*inputs,torch.device('cuda:0'))
                torch.cuda.synchronize()
        else:
            export(a,out,r,*inputs,torch.device('cpu'))
        e.recheck()
        if any(sha256(ROOT/p)!=digest for p,digest in hashes.items()):
            raise ValueError('START frozen feature implementation changed')
        r.update(status='completed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock',None)
        r.update(ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(out/'run.json',r)


if __name__=='__main__':
    main()
