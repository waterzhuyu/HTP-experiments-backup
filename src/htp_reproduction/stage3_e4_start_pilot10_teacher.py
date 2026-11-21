"""Fit the upstream START architecture on only the certified pilot10 TRAIN routes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from . import stage3_e4_start_pilot10_data as data
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e4_start_pilot10_teacher'
UPSTREAM_FILE = 'libcity/model/trajectory_embedding/BERT.py'
CONFIG = dict(epochs=8, batch_size=32, lr=2e-4, warmup_epochs=1, weight_decay=.01,
              grad_clip=5., seed=data.SEED, temperature=.05, mlm_weight=.6, contrastive_weight=.4,
              trim_fraction=.8, shift_max_minutes=60, mask_fraction=.15, mean_mask_span=2.,
              maximum_positions=512, dtype='float32', fp32_matmul_precision='high_on_cuda')
MODEL = dict(d_model=256, n_layers=6, attn_heads=8, mlp_ratio=4, dropout=.1, drop_path=.3,
             attn_drop=.1, type_ln='post', future_mask=False, add_cls=True, pooling='cls',
             add_time_in_day=True, add_day_in_week=True, add_pe=True, add_gat=True,
             gat_heads_per_layer=[8,16,1], gat_features_per_layer=[16,16,256], gat_dropout=.1,
             gat_avg_last=True, load_trans_prob=True, add_temporal_bias=True, temporal_bias_dim=64,
             use_mins_interval=False)


def load_data(a,e):
    path = a.inputs/'run.json'
    if e.check(path,a.inputs_sha256) != a.inputs_sha256:
        raise ValueError('Exact input receipt required')
    receipt = e.record(path)
    for k,v in dict(kind=data.KIND,status='completed',phase='completed',city=a.city,policy=POLICY,
                    seed=data.SEED,test_dispatch_allowed=False,data_fraction=.1).items():
        if receipt.get(k)!=v:
            raise ValueError('Unexpected E4 input source field: '+k)
    if receipt['positional_capacity_required'] > CONFIG['maximum_positions']:
        raise ValueError('Whole-route retention exceeds the original START positional support')
    expected = sorted(set(code_paths(data.__file__)) | {str(data.TEACHERS.relative_to(ROOT))})
    verify_code(receipt,e,sources=expected)
    teacher = data.upstream(e)
    if teacher != receipt['teacher']:
        raise ValueError('The START weight-free source changed')
    filenames = ('train_occurrences.npz','graph.npz')
    supplies = {}
    for name in filenames:
        path = a.inputs/name
        e.check(path,receipt['output_sha256'][name])
        with np.load(path,allow_pickle=False) as arrays:
            supplies[name] = {k:arrays[k] for k in arrays.files}
    train, graph = (supplies[n] for n in filenames)
    sizes = np.diff(train['offsets'])
    manifest = owned(Path(receipt['population_manifest']))
    ids_file = manifest/'train_traj_ids.npy'
    e.check(manifest/'run.json',receipt['population_manifest_sha256'])
    e.check(ids_file,receipt['source_sha256'][str(ids_file)])
    expected_ids = np.load(ids_file,allow_pickle=False)
    if (not np.array_equal(train['traj_ids'],expected_ids)
            or len(sizes)!=receipt['splits']['train']['rows'] or train['offsets'][0]!=0
            or (sizes <= 0).any() or sizes.max()+1>CONFIG['maximum_positions']
            or train['offsets'][-1]!=len(train['road_ids'])):
        raise ValueError('Complete frozen TRAIN support required')
    counts, edges = graph['train_edge_counts'], graph['edge_index']
    n,v = receipt['static_road_count'],receipt['vocabulary_size']
    if (not np.isfinite(graph['node_features']).all() or graph['node_features'].shape!=(v,receipt['node_feature_dim'])
            or edges.shape!=(2,len(counts)) or (edges<0).any() or (edges>=v).any()
            or n+data.ROAD_OFFSET!=v or len(counts)!=receipt['graph_edges']
            or counts.sum()!=receipt['train_transition_occurrences'] or train['road_ids'].min()<0
            or train['road_ids'].max()>=n or not np.isfinite(train['entry_seconds']).all()):
        raise ValueError('START road feature/graph and route support differ')
    incoming = np.bincount(edges[1],weights=counts,minlength=v)
    denominator = incoming[edges[1]]
    expected_p = np.divide(counts,denominator,out=np.zeros_like(denominator),where=denominator>0)
    if not np.array_equal(expected_p.astype(np.float32)[:,None],graph['loc_trans_prob']):
        raise ValueError('Graph probabilities differ from TRAIN counts')
    return receipt, train, graph


def model_from_source(receipt, device, *, compact=True):
    root = owned(Path(receipt['teacher']['path']))
    path = root/UPSTREAM_FILE
    if sha256(path) != receipt['teacher']['source_files'][UPSTREAM_FILE]:
        raise ValueError('Upstream START model source mismatch')
    ns = runpy.run_path(str(path))
    old = ns['GAT']
    class IndexedGAT(old):
        """Use the upstream GAT, with direct shared node-table indexing."""
        def forward(self,node_features,edge_index_input,edge_prob_input,x):
            states, _, _ = self.gat_net((node_features,edge_index_input,edge_prob_input))
            return states[x]
    model_type = ns['BERTContrastiveLM']
    if compact:
        ns['BERTEmbedding'].__init__.__globals__['GAT'] = IndexedGAT
    cfg = dict(MODEL,device=device)
    info = dict(vocab_size=receipt['vocabulary_size'],usr_num=0,node_fea_dim=receipt['node_feature_dim'])
    return model_type(cfg,info).to(device)


def graph_on_device(graph,device):
    keys = ('node_features','edge_index','loc_trans_prob')
    return {k:torch.from_numpy(graph[k]).to(device) for k in keys}


def masked_span(length,rng):
    active = np.empty(length,dtype=bool)
    ratio = CONFIG['mask_fraction']
    stop = 1/CONFIG['mean_mask_span']
    state = rng.random() < ratio
    for i in range(length):
        active[i] = state
        p = stop if state else stop*ratio/(1-ratio)
        if rng.random() < p:
            state = not state
    if not active.any():
        active[rng.integers(length)] = True
    return active


def make_view(road_rows,time_rows,city,device):
    lengths = [len(x) for x in road_rows]
    n,t = len(lengths),max(lengths)+1
    seq = np.zeros((n,t,5),dtype=np.int64)
    temporal = np.zeros((n,t,t),dtype=np.float32)
    valid = np.zeros((n,t),dtype=bool)
    observed = pd.to_datetime(np.concatenate(time_rows),unit='s',utc=True).tz_convert(data.TZ[city])
    mins = (observed.hour*60+observed.minute+1).to_numpy()
    day = (observed.weekday+1).to_numpy()
    cursor = 0
    for i,(roads,seconds,k) in enumerate(zip(road_rows,time_rows,lengths,strict=True)):
        valid[i,:k+1] = True
        seq[i,0,0] = data.SPECIAL['cls']
        seq[i,0,1] = int(seconds[0])
        seq[i,1:k+1,0] = roads+data.ROAD_OFFSET
        seq[i,1:k+1,1] = seconds.astype(np.int64)
        seq[i,1:k+1,2] = mins[cursor:cursor+k]
        seq[i,1:k+1,3] = day[cursor:cursor+k]
        relative = np.concatenate(([0.],seconds-seconds[0]))
        temporal[i,:k+1,:k+1] = np.abs(relative[:,None]-relative[None,:])
        cursor += k
    return tuple(torch.from_numpy(a).to(device) for a in (seq,valid,temporal))


def batch_views(train,indices,city,epoch,device):
    roads,times,trims,trim_times,shifts,mask = [],[],[],[],[],[]
    for idx in indices:
        first,last = train['offsets'][idx:idx+2]
        road,ts = train['road_ids'][first:last],train['entry_seconds'][first:last]
        trip = int(train['traj_ids'][idx])
        rng = np.random.default_rng(np.random.SeedSequence([data.SEED,epoch,trip]))
        k = max(1,math.ceil(CONFIG['trim_fraction']*len(road)))
        low = int(rng.integers(len(road)-k+1))
        minutes = CONFIG['shift_max_minutes']
        shift = 60*int(rng.integers(-minutes,minutes+1))
        roads.append(road);times.append(ts)
        trims.append(road[low:low+k]);trim_times.append(ts[low:low+k])
        shifts.append(ts+shift)
        mask.append(masked_span(len(road),rng))
    first = make_view(trims,trim_times,city,device)
    second = make_view(roads,shifts,city,device)
    original = make_view(roads,times,city,device)
    seq,keep,temporal = original
    full_mask = np.zeros(tuple(keep.shape),dtype=bool)
    for i,row in enumerate(mask):
        full_mask[i,1:1+len(row)] = row
    active = torch.from_numpy(full_mask).to(device)
    replaced = seq.clone()
    replaced[active] = 0
    replaced[:,:,0].masked_fill_(active,data.SPECIAL['mask'])
    return first,second,((replaced,keep,temporal),active,seq[:,:,0][active])


def encode(model,view,graph):
    sequence,keep,temporal = view
    result,_,_ = model.bert(sequence,keep,batch_temporal_mat=temporal,graph_dict=graph)
    return result


def simclr(left,right):
    joined = F.normalize(torch.cat((left,right)),dim=1)
    n = len(left)
    idx = torch.arange(2*n,device=joined.device)
    similarity = (joined@joined.T)/CONFIG['temperature']
    similarity = similarity.masked_fill(torch.eye(2*n,device=joined.device,dtype=torch.bool),-torch.inf)
    return F.cross_entropy(similarity,(idx+n)%(2*n))


def losses(model,views,graph):
    left,right,(masked,active,labels) = views
    left_z = model.pooler(encode(model,left,graph),left[1])
    right_z = model.pooler(encode(model,right,graph),right[1])
    contrastive = simclr(left_z,right_z)
    # The upstream MLM head is position-separable. Project only scored rows.
    hidden = encode(model,masked,graph)
    logits = model.mask_l.linear(hidden[active])
    masked_loss = F.cross_entropy(logits,labels)
    total = CONFIG['mlm_weight']*masked_loss+CONFIG['contrastive_weight']*contrastive
    return total, masked_loss, contrastive, (logits.argmax(-1)==labels).sum(),len(labels)


def fit(a,r,receipt,train,arrays,device):
    torch.manual_seed(data.SEED)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(data.SEED)
        torch.set_float32_matmul_precision('high')
    model = model_from_source(receipt,device)
    graph = graph_on_device(arrays,device)
    optim = torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    r['parameters'] = sum(p.numel() for p in model.parameters())
    n = len(train['traj_ids'])
    size = CONFIG['batch_size']
    per_epoch = math.ceil(n/size)
    steps = per_epoch*CONFIG['epochs']
    warmup = per_epoch*CONFIG['warmup_epochs']
    def lr_weight(step):
        if step < warmup:
            return (step+1)/warmup
        return .5*(1+math.cos(math.pi*(step-warmup)/(steps-warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim,lr_weight)
    r.update(planned_full_steps=steps,train_rows=n,epochs=[],optimizer_steps=0)
    for epoch in range(CONFIG['epochs'] if a.mode=='full' else 1):
        if a.mode=='full':
            order = np.random.default_rng(data.SEED+epoch).permutation(n)
        else:
            order = np.argsort(-np.diff(train['offsets']),kind='stable')[:2]
        masked_sum = contrastive_sum = loss_sum = count_right = count_mask = seen = 0
        started = time.monotonic()
        for start in range(0,len(order),size):
            idx = order[start:start+size]
            views = batch_views(train,idx,a.city,epoch,device)
            optim.zero_grad(set_to_none=True)
            loss,lm,cl,right,mask_count = losses(model,views,graph)
            if not torch.isfinite(loss):
                raise FloatingPointError('START training produced nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['grad_clip'],error_if_nonfinite=True)
            optim.step()
            scheduler.step()
            seen += len(idx)
            masked_sum += float(lm.detach())*mask_count
            contrastive_sum += float(cl.detach())*len(idx)
            loss_sum += float(loss.detach())*len(idx)
            count_right += int(right.detach())
            count_mask += mask_count
            r['optimizer_steps'] += 1
            if r['optimizer_steps']==1 or r['optimizer_steps']%50==0:
                r['current_epoch'] = epoch+1
                r['epoch_seen'] = seen
                r['last_batch_loss'] = float(loss.detach())
                dump_json(a.output/'run.json',r)
                print(json.dumps(dict(step=r['optimizer_steps'],epoch=epoch+1,rows=seen,loss=float(loss.detach()))),flush=True)
        if a.mode=='full' and (seen!=n or not np.array_equal(np.sort(order),np.arange(n))):
            raise ValueError('Each teacher epoch must use all frozen TRAIN exactly once')
        r['epochs'].append(dict(epoch=epoch+1,train_visits=seen,mean_loss=loss_sum/seen,
                               mlm_loss=masked_sum/count_mask,masked_road_acc=count_right/count_mask,
                               contrastive_loss=contrastive_sum/seen,masked_occurrences=count_mask,
                               trip_order_sha256=hashlib.sha256(train['traj_ids'][order].astype('<i8').tobytes()).hexdigest(),
                               seconds=time.monotonic()-started))
        dump_json(a.output/'run.json',r)
    if a.mode=='full' and r['optimizer_steps']!=steps:
        raise ValueError('Full START teacher budget differs')
    weights = a.output/'teacher_weights.pt'
    torch.save(model.cpu().eval().requires_grad_(False).state_dict(),weights)
    r.update(teacher_weights_sha256=sha256(weights),frozen_for_downstream=True,
             release_for_distillation=a.mode=='full',weights=str(weights))
    if a.mode=='full':
        ckpt = a.output/'training_state.pt'
        torch.save(dict(optimizer=optim.state_dict(),scheduler=scheduler.state_dict(),
                        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),
                        epochs_completed=CONFIG['epochs'],updates=steps),ckpt)
        r['training_state_sha256'] = sha256(ckpt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=data.TZ,required=True)
    p.add_argument('--mode',choices=('engineering','full'),required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--inputs-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int)
    a = p.parse_args()
    gpu = a.mode=='full'
    if (gpu!=(a.gpu is not None) or (gpu and a.gpu<0)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=('' if not gpu else str(a.gpu))):
        p.error('Engineering requires CPU and full teacher fitting requires one idle explicit CUDA card')
    a.inputs,a.output = owned(a.inputs),owned(a.output)
    torch.set_num_threads(2 if gpu else 1)
    git = revision()
    hashes = {n:sha256(ROOT/n) for n in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    e = Evidence()
    r = dict(kind=KIND,status='running',mode=a.mode,city=a.city,seed=data.SEED,device='cpu',gpu=a.gpu,
             config=CONFIG,model=MODEL,git_revision=git,source_code_sha256=hashes,policy=POLICY,data_fraction=.1,
             inputs=str(a.inputs),inputs_sha256=a.inputs_sha256,test_dispatch_allowed=False,
             no_validation_fitting=True,loss='0.6 masked-road mean CE + 0.4 symmetric 2B SimCLR mean CE',
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=0)
    dump_json(a.output/'run.json',r)
    try:
        receipt,train,graph = load_data(a,e)
        r.update(upstream_revision=receipt['teacher']['upstream_revision'],
                 vocabulary_size=receipt['vocabulary_size'],population_manifest=receipt['population_manifest'])
        if gpu:
            with claim_gpus([a.gpu]):
                r['launch_idle_recheck'] = idle_unreserved(a.gpu)
                torch.cuda.set_device(0)
                r['device'] = torch.cuda.get_device_name(0)
                r['_gpu_clock'] = time.monotonic()
                fit(a,r,receipt,train,graph,torch.device('cuda:0'))
                torch.cuda.synchronize()
        else:
            fit(a,r,receipt,train,graph,torch.device('cpu'))
        e.recheck()
        if any(sha256(ROOT/n)!=h for n,h in hashes.items()):
            raise ValueError('START training code changed')
        r.update(status='completed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock',None)
        r.update(ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
