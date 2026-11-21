"""Prepare frozen E3-c native features for the E-detail head comparison."""
import argparse
from datetime import datetime,timezone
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

from .common import ROOT,dump_json,revision,sha256
from .stage234_pilot10 import POLICY, PilotNativeDataset, SPLITS
from .stage2_generation_decode import inverse_gps
from .stage2_pilot10_encoded_source import Pilot10EncodedSource
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_vector_check import geometry_bank
from .stage3_e5_pilot10_cost import cpu_slot
from .stage3_e5_pilot10_reconstruction import decode_native
from .stage3_e5_pilot10_training import code_paths

RADIUS=6371000.


def tangent_frame(points,road_ids,geometry,scale):
    """Forward tangent and left normal at the nearest nonzero directed segment."""
    points=np.asarray(points,dtype=np.float64)
    road_ids=np.asarray(road_ids,dtype=np.int64)
    if (points.shape!=(len(road_ids),2) or not np.isfinite(points).all()
            or np.any(road_ids<0) or np.any(road_ids>=len(geometry))):
        raise ValueError('Points must align with valid road IDs')
    result=np.empty((len(points),2,2),dtype=np.float64)
    for road in np.unique(road_ids):
        use=road_ids==road
        coords=geometry[int(road)]
        origin=coords[0]
        line=(coords-origin)*scale
        vectors=np.diff(line,axis=0)
        squared=np.sum(vectors*vectors,axis=1)
        live=squared>0
        if not live.any():
            raise ValueError('Road has no directed geometric support')
        vectors,starts,squared=vectors[live],line[:-1][live],squared[live]
        delta=(points[use]-origin)[:,None,:]*scale-starts
        fraction=np.clip(np.sum(delta*vectors,axis=2)/squared,0,1)
        distance=np.sum((delta-fraction[:,:,None]*vectors)**2,axis=2)
        # At an equal-distance vertex use the earliest segment, deterministically.
        nearest=np.argmin(distance,axis=1)
        tangent=vectors[nearest]/np.sqrt(squared[nearest,None])
        result[use,0]=tangent
        result[use,1]=np.column_stack((-tangent[:,1],tangent[:,0]))
    return result


def continuity(occurrence,time_s,cadence):
    """Within-trip/occurrence AR transitions. Retain duplicate timestamps as reset points."""
    occurrence,time_s=np.asarray(occurrence),np.asarray(time_s,dtype=np.float64)
    if (occurrence.shape!=time_s.shape or time_s.ndim!=1 or not len(time_s)
            or not np.isfinite(time_s).all() or cadence<=0):
        raise ValueError('Aligned finite times and positive cadence required')
    gaps=np.diff(time_s)
    if np.any(gaps<0):
        raise ValueError('Native times regress')
    reset=np.r_[True,(np.diff(occurrence)!=0)|(gaps==0)]
    ratios=np.r_[1.,gaps/cadence]
    ratios[reset]=1.
    return ratios.astype(np.float32),reset


def trip_features(model,export,item,bank,bank_lengths,roads,geometry,scale,norm,cadence):
    truth=item['record']
    if export['traj_id']!=int(truth['traj_id']) or export['route']!=list(truth['path']):
        raise ValueError('Encoded and reference trip/route differ')
    captured=[]
    def capture(_module,inputs):
        captured.append(inputs[0])
    hook=model.backbone.dxy_head.register_forward_pre_hook(capture)
    try:
        pred=decode_native(model,export,bank,bank_lengths)
    finally:
        hook.remove()
    n=export['selected_points']
    if len(captured)!=1 or captured[0].ndim!=3:
        raise ValueError('Expected one original point-feature tensor')
    features=np.concatenate([row[:size].detach().numpy() for row,size in
        zip(captured[0],export['block_counts'],strict=True)])
    ref=np.asarray(truth['gps_seq'],dtype=np.float64)
    ref_delta=np.asarray(truth['dxy'],dtype=np.float64)
    occurrence=np.asarray(item['occurrence'])
    times=np.asarray(truth['time_seq'],dtype=np.float64)
    if (len(features)!=n or ref.shape!=ref_delta.shape or ref.shape!=(n,2)
            or occurrence.shape!=(n,) or not np.isfinite(features).all()
            or not np.isfinite(ref).all() or not np.isfinite(ref_delta).all()):
        raise ValueError('Native decoder feature support differs')
    mean=np.array([norm['mean_dx'],norm['mean_dy']])
    std=np.array([norm['std_dx'],norm['std_dy']])
    baseline=pred['pred_dxy']*std+mean
    projected=inverse_gps([dict(pred,pred_dxy=np.broadcast_to(-mean/std,(n,2)))],norm,roads)[0]
    center=np.asarray(projected['gps_traj'],dtype=np.float64)
    basis=tangent_frame(center,projected['road_traj'],geometry,scale)
    true_roads=np.asarray(truth['path'])[occurrence]
    condition=tangent_frame(ref-ref_delta,true_roads,geometry,scale)
    target=np.einsum('pij,pj->pi',condition,ref_delta*scale)
    gap,reset=continuity(occurrence,times,cadence)
    return dict(hidden=features,target_local_m=target.astype(np.float32),pred_basis=basis.astype(np.float32),
        baseline_offset_m=(baseline*scale).astype(np.float32),center_lonlat=center,
        reference_lonlat=ref,timestamps_s=times,pred_road_id=np.asarray(projected['road_traj'],dtype=np.int32),
        ref_road_id=true_roads.astype(np.int32),gap_ratio=gap,reset=reset)


def now():
    return datetime.now(timezone.utc).isoformat()


def execute(args,record):
    model,source,proof=load_terminal_pilot10(args.tokenizer,city=args.city,variant='E3-c',manifest_path=args.manifest)
    encoded=Pilot10EncodedSource(args.encoded,source,view='full_native',variant='E3-c',expected_model_provenance=proof)
    e=source['evidence']
    file=source['data']/'rn/edge_info.csv'
    e.check(file,source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads=pd.read_csv(file)
    geometry=[np.asarray(shapely.from_wkt(w).coords) for w in roads.geometry]
    bank,bank_lengths=geometry_bank(source)
    mbr=source['cfg']['mbr']
    mid=(mbr['min_lat']+mbr['max_lat'])/2
    scale=RADIUS*np.pi/180*np.array([np.cos(np.deg2rad(mid)),1.])
    norm=source['population']['normalization']
    cadence=10. if args.city=='chengdu' else 15.
    record.update(phase='extract_features',model_provenance=proof,selected_counts=source['counts'],
        encoded_run_sha256=sha256(encoded.path/'run.json'),meter_scale=scale.tolist(),native_cadence_s=cadence,
        normalization=norm,splits={},source_sha256=e.hashes.copy(),decoder_hidden_dimensions=model.backbone.dxy_head[0].in_features)
    dump_json(args.output/'run.json',record)
    for split in SPLITS:
        native=PilotNativeDataset(args.city,args.manifest,split)
        observed=record['splits'][split]=dict(status='running',trips=0,points=0,resets=0,shards=[])
        folder=args.output/split
        folder.mkdir()
        for idx,chunk in enumerate(encoded.chunks(split)):
            trip_ids=[]
            offsets=[0]
            entries=[]
            for row in chunk:
                item=native[observed['trips']+len(trip_ids)]
                feature=trip_features(model,row,item,bank,bank_lengths,roads,geometry,scale,norm,cadence)
                trip_ids.append(int(row['traj_id']))
                offsets.append(offsets[-1]+row['selected_points'])
                entries.append(feature)
            combined={k:np.concatenate([x[k] for x in entries]) for k in entries[0]}
            path=folder/f'chunk_{idx:06d}.npz'
            with path.open('xb') as handle:
                np.savez(handle,traj_ids=np.asarray(trip_ids),offsets=np.asarray(offsets),**combined)
            observed.update(trips=observed['trips']+len(trip_ids),points=observed['points']+offsets[-1],
                            resets=observed['resets']+int(combined['reset'].sum()))
            observed['shards'].append(dict(path=str(path),sha256=sha256(path),trips=len(trip_ids),points=offsets[-1]))
            dump_json(args.output/'run.json',record)
            print(json.dumps(dict(split=split,trips=observed['trips'],points=observed['points'])),flush=True)
        if observed['trips']!=source['counts'][split]:
            raise ValueError(f'Incomplete selected {split}')
        observed['status']='completed'
        dump_json(args.output/'run.json',record)
    e.recheck()
    record['source_sha256']=e.hashes.copy()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--city',required=True,choices=('chengdu','porto'))
    for name in ('tokenizer','manifest','encoded','output'):
        ap.add_argument('--'+name,required=True,type=Path)
    args=ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        ap.error('CPU feature cache requires empty CUDA visibility')
    torch.set_num_threads(1)
    args.output=owned(args.output)
    git=revision()
    with cpu_slot():
        args.output.mkdir(parents=True,exist_ok=False)
        started=time.monotonic()
        paths=set(code_paths(__file__) + ['third_party/htp/stage3_traj_generation.py'])
        record=dict(kind='stage3_e_detail_pilot10_frozen_features',status='running',phase='authenticate_sources',
            city=args.city,variant='E3-c',seed=42,device='cpu',cpu_threads=1,gpu_hours=0,
            data_fraction=.1,population_policy=POLICY,test_dispatch_allowed=False,formal_hypothesis_result=False,
            trainable_steps=0,support='Oracle true block counts, native point times, full observed route and codes',
            git_revision=git,source_code_sha256={p:sha256(ROOT/p) for p in paths},started_utc=now(),
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
        dump_json(args.output/'run.json',record)
        try:
            execute(args,record)
            if any(sha256(ROOT/p)!=d for p,d in record['source_code_sha256'].items()):
                raise ValueError('Feature source changed during extraction')
            record.update(status='completed',phase='completed')
        except BaseException:
            record.update(status='failed',error=traceback.format_exc())
            raise
        finally:
            record.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
            dump_json(args.output/'run.json',record)


if __name__=='__main__':
    main()
