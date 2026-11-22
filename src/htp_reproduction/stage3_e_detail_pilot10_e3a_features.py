"""Export frozen E3-a full-trip decoder inputs for the four E-detail heads."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import shapely
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, PilotNativeDataset, SPLITS
from .stage2_generation_decode import inverse_gps
from .stage2_pilot10_encoded_source import Pilot10EncodedSource
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_vector_check import geometry_bank
from .stage3_e_detail_pilot10_features import RADIUS, continuity, tangent_frame
from .stage3_e5_pilot10_cost import cpu_slot
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e_detail_pilot10_e3a_frozen_features'
VARIANT = 'E3-a'


def sources():
    return sorted(set(code_paths(__file__))|{'third_party/htp/stage3_traj_generation.py'})


@torch.no_grad()
def trip_features(model,export,item,bank,lengths,roads,geometry,scale,norm,cadence):
    truth=item['record']
    if export['traj_id']!=int(truth['traj_id']) or export['route']!=list(truth['path']):
        raise ValueError('Frozen E3-a encoding and native trajectory differ')
    code=torch.as_tensor(export['codes'],dtype=torch.long)
    route=torch.as_tensor(export['route'],dtype=torch.long)
    bits=torch.as_tensor([export['length_bits']],dtype=torch.long)
    route_lengths = lengths[route]
    # The vendor decoder builds its mask from this trip's longest road geometry.
    route_geometry = bank[route, :int(route_lengths.max())]
    captured=[]
    hook=model.dxy_head.register_forward_pre_hook(lambda _,inputs: captured.append(inputs[0]))
    try:
        percent,dxy,count=model.decode(code,torch.tensor([len(code)]),bits,route[None]+1,
                                       route_geometry,route_lengths)
    finally:
        hook.remove()
    n=export['selected_points']
    if len(captured)!=1 or int(count[0])!=n or captured[0].shape!=(n,model.dxy_head[0].in_features):
        raise ValueError('Decoder feature, Qwen length bits or native point count changed')
    hidden=captured[0].numpy()
    p,xy=percent[0,:n].numpy(),dxy[0,:n].numpy()
    ref=np.asarray(truth['gps_seq'],dtype=np.float64)
    delta=np.asarray(truth['dxy'],dtype=np.float64)
    occurrence=np.asarray(item['occurrence'])
    times=np.asarray(truth['time_seq'],dtype=np.float64)
    if (ref.shape!=(n,2) or delta.shape!=ref.shape or occurrence.shape!=(n,) or np.any(occurrence<0)
            or np.any(occurrence>=len(route)) or any(not np.isfinite(x).all() for x in (hidden,p,xy,ref,delta))):
        raise ValueError('Expected finite aligned native and predicted geometry')
    mean=np.array([norm['mean_dx'],norm['mean_dy']])
    std=np.array([norm['std_dx'],norm['std_dy']])
    base=(xy*std+mean)*scale
    projected=inverse_gps([dict(traj_id=export['traj_id'],pred_percent=p,
        pred_dxy=np.broadcast_to(-mean/std,(n,2)),gen_road_seq=route.numpy(),real_road_seq=[])],norm,roads)[0]
    center=np.asarray(projected['gps_traj'],dtype=np.float64)
    pred_road=np.asarray(projected['road_traj'],dtype=np.int32)
    basis=tangent_frame(center,pred_road,geometry,scale)
    ref_road=route.numpy()[occurrence].astype(np.int32)
    condition=tangent_frame(ref-delta,ref_road,geometry,scale)
    local=np.einsum('pij,pj->pi',condition,delta*scale)
    gap,reset=continuity(occurrence,times,cadence)
    return dict(hidden=hidden,target_local_m=local.astype(np.float32),pred_basis=basis.astype(np.float32),
                baseline_offset_m=base.astype(np.float32),center_lonlat=center,reference_lonlat=ref,
                timestamps_s=times,pred_road_id=pred_road,ref_road_id=ref_road,gap_ratio=gap,reset=reset)


def execute(a,r):
    model,source,proof=load_terminal_pilot10(a.tokenizer,city=a.city,variant=VARIANT,manifest_path=a.manifest)
    encoded=Pilot10EncodedSource(a.encoded,source,view='full_native',variant=VARIANT,expected_model_provenance=proof)
    e=source['evidence']
    e.check(a.h2_review,a.h2_review_sha256)
    review=json.loads(a.h2_review.read_bytes())
    if (review.get('status')!='completed' or review.get('kind')!='stage2_pilot10_h2_destination_gate_review'
            or review.get('downstream_reference')!=VARIANT):
        raise ValueError('Completed E3-a stage-2 reference required')
    file=source['data']/'rn/edge_info.csv'
    e.check(file,source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads=pd.read_csv(file)
    geometry=[np.asarray(shapely.from_wkt(w).coords) for w in roads.geometry]
    bank,lengths=geometry_bank(source)
    mbr=source['cfg']['mbr']
    mid=(mbr['min_lat']+mbr['max_lat'])/2
    scale=RADIUS*np.pi/180*np.array([np.cos(np.deg2rad(mid)),1.])
    norm=source['population']['normalization']
    cadence=10. if a.city=='chengdu' else 15.
    r.update(phase='extract_features',model_provenance=proof,selected_counts=source['counts'],
        encoded_run_sha256=sha256(encoded.path/'run.json'),meter_scale=scale.tolist(),native_cadence_s=cadence,
        normalization=norm,splits={},decoder_hidden_dimensions=model.dxy_head[0].in_features)
    dump_json(a.output/'run.json',r)
    for split in SPLITS:
        native=PilotNativeDataset(a.city,a.manifest,split)
        native.source['evidence'].recheck()
        status=r['splits'][split]=dict(status='running',trips=0,points=0,resets=0,shards=[])
        folder=a.output/split
        folder.mkdir()
        for index,chunk in enumerate(encoded.chunks(split)):
            ids=[]
            offsets=[0]
            features=[]
            for row in chunk:
                item=native[status['trips']+len(ids)]
                result=trip_features(model,row,item,bank,lengths,roads,geometry,scale,norm,cadence)
                ids.append(int(row['traj_id']))
                offsets.append(offsets[-1]+row['selected_points'])
                features.append(result)
            arrays={k:np.concatenate([x[k] for x in features]) for k in features[0]}
            out=folder/f'chunk_{index:06d}.npz'
            with out.open('xb') as f:
                np.savez(f,traj_ids=np.asarray(ids),offsets=np.asarray(offsets),**arrays)
            status['trips']+=len(ids)
            status['points']+=offsets[-1]
            status['resets']+=int(arrays['reset'].sum())
            status['shards'].append(dict(path=str(out),sha256=sha256(out),trips=len(ids),points=offsets[-1]))
            dump_json(a.output/'run.json',r)
            print(json.dumps(dict(split=split,trips=status['trips'],points=status['points'])),flush=True)
        if status['trips']!=source['counts'][split]:
            raise ValueError('Expected complete frozen split')
        status['status']='completed'
        native.source['evidence'].recheck()
        dump_json(a.output/'run.json',r)
    e.recheck()
    r['source_sha256']=e.hashes.copy()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--city',required=True,choices=('chengdu','porto'))
    for name in ('tokenizer','manifest','encoded','h2-review','output'):
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--h2-review-sha256',required=True)
    a=cli.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        cli.error('CPU feature cache requires empty CUDA visibility')
    torch.set_num_threads(1)
    for name in ('tokenizer','manifest','encoded','h2_review','output'):
        setattr(a,name,owned(getattr(a,name)))
    hashes={n:sha256(ROOT/n) for n in sources()}
    with cpu_slot():
        a.output.mkdir(parents=True,exist_ok=False)
        started=time.monotonic()
        r=dict(kind=KIND,status='running',phase='authenticate_sources',city=a.city,variant=VARIANT,
               seed=42,data_fraction=.1,population_policy=POLICY,device='cpu',cpu_threads=1,gpu_hours=0,
               test_dispatch_allowed=False,formal_hypothesis_result=False,trainable_steps=0,
               support='Own authenticated full native RQ sequence and true observed route, count and time',
               h2_review_sha256=a.h2_review_sha256,git_revision=revision(),source_code_sha256=hashes,
               started_utc=datetime.now(timezone.utc).isoformat(),
               command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
        dump_json(a.output/'run.json',r)
        try:
            execute(a,r)
            if any(sha256(ROOT/n)!=digest for n,digest in hashes.items()):
                raise ValueError('Feature exporter code changed')
            r.update(status='completed',phase='completed')
        except BaseException:
            r.update(status='failed',error=traceback.format_exc())
            raise
        finally:
            r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
            dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
