"""Evaluate frozen E-detail heads on the same authenticated E3-c generated tokens."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import wasserstein_distance
import shapely
import torch

from .common import ROOT, dump_json, revision, sha256
from .official_metrics import official
from .stage2_generation_decode import EmittedDecoder, emitted_support, inverse_gps
from .stage2_generation_decode_run import DECODE_SCHEMA
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import write_prediction_shard
from .stage2_pilot10_decoded_source import validate_decoded_support
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import PortablePredictions, checked_decoded, native_assets, required
from .stage2_pilot10_task_corpus import pin
from .stage3_e_detail_pilot10_features import RADIUS, continuity, tangent_frame
from .stage3_e_detail_pilot10_heads import FlowHead, LocalHead, OFFSET_SCALE_M, flow_batch
from .stage3_e_detail_pilot10_metrics import lateral_acf, projected_lateral
from .stage3_e_detail_pilot10_train import HEADS, compare
from . import stage3_e_detail_pilot10_train as train
from .stage3_e5_pilot10_training import code_paths, verify_code


GENERATE_FIELDS = ('traj_id', 'answer_text', 'given_route', 'stopped_on_eos', 'hit_generation_cap')
TRAIN_EXTRAS = {'third_party/htp/stage3_traj_generation.py', 'third_party/htp/stage4_evaluation.py'}
DETAIL_SAMPLE_SEED = 42042
GATE = dict(improve=('acf1',), protect=('lateral','pr','speed','stop'))


def load_heads(args, raw, model):
    e = raw.evidence
    path = args.heads_run/'run.json'
    e.check(path,args.heads_sha256)
    record = e.record(path)
    required(record,dict(kind='stage3_e_detail_pilot10_head_comparison',status='completed',
        city=raw.record['city'],seed=42,data_fraction=.1,test_dispatch_allowed=False,
        model_provenance=raw.record['model_provenance'],heads=list(HEADS)))
    verify_code(record,e,paths=sorted(set(code_paths(train.__file__))|TRAIN_EXTRAS))
    trunk = model.backbone.dxy_head[0].state_dict()
    models = {}
    for kind, spec in record['head_runs'].items():
        folder = owned(spec['path'])
        if folder != args.heads_run/kind:
            raise ValueError('Detail head must come from the requested fit')
        manifest = folder/'run.json'
        e.check(manifest,spec['run_sha256'])
        r = e.record(manifest)
        required(r,dict(kind='stage3_e_detail_pilot10_head',status='completed',head=kind,city=record['city'],
                        seed=42,model_provenance=record['model_provenance'],test_dispatch_allowed=False))
        c = folder/'head.pt'
        if r['checkpoint_sha256'] != r['output_sha256'][c.name]:
            raise ValueError('Head checkpoint digest differs across receipts')
        e.check(c,r['checkpoint_sha256'])
        # The signed, trusted training artifact also stores the producer TorchVersion.
        saved = torch.load(c,map_location='cpu',weights_only=False)
        if saved['head'] != kind or saved['config']['model_provenance'] != record['model_provenance']:
            raise ValueError('Detail head parameters were fitted with a different tokenizer')
        head = FlowHead(trunk['weight'].shape[1]) if kind=='flow' else LocalHead(kind,trunk)
        head.load_state_dict(saved['state'],strict=True)
        if any(not torch.isfinite(p).all() for p in head.parameters()):
            raise ValueError('Invalid learned detail parameters')
        models[kind] = head.eval().requires_grad_(False)
    if tuple(models) != HEADS:
        raise ValueError('All four frozen detail heads required in original order')
    return models


def capture_generated(decoder, row, saved, geometry, scale):
    emitted = {k:row[k] for k in GENERATE_FIELDS}
    support = emitted_support(emitted,variant=decoder.variant,num_roads=len(decoder.roads),
                              cadence_seconds=decoder.cadence)
    model = decoder.model.backbone
    hidden, progress = [], []
    hooks = [model.dxy_head.register_forward_pre_hook(lambda mod, inp: hidden.append(inp[0])),
             model.percent_head.register_forward_hook(lambda mod, inp, out: progress.append(out))]
    try:
        replay = decoder.decode(emitted)
    finally:
        for hook in hooks:
            hook.remove()
    for field in ('gps_traj','road_traj','timestamps_s'):
        if not np.array_equal(replay[field],np.asarray(saved[field])):
            raise ValueError('Frozen Cartesian replay differs from the certified generation')
    if len(hidden)!=1 or len(progress)!=1:
        raise ValueError('One frozen hidden and progress tensor per emitted trip required')
    lengths = support['point_lengths']
    x = torch.cat([h[:int(n)] for h,n in zip(hidden[0],lengths,strict=True)])
    percent = torch.cat([p[:int(n),0] for p,n in zip(progress[0],lengths,strict=True)]).numpy()
    if len(x) != len(percent) or len(x) != support['generated_point_count'] or not torch.isfinite(x).all():
        raise ValueError('Point features differ from token-only support')
    norm = decoder.normalization
    mean = np.array([norm['mean_dx'],norm['mean_dy']])
    std = np.array([norm['std_dx'],norm['std_dy']])
    center = inverse_gps([dict(traj_id=row['traj_id'],pred_percent=percent,
        pred_dxy=np.broadcast_to(-mean/std,(len(x),2)),gen_road_seq=support['roads'],
        real_road_seq=[])],norm,decoder.roads)[0]
    if not np.array_equal(center['road_traj'],replay['road_traj']):
        raise ValueError('Frozen road-center assignment changed with an offset-only intervention')
    basis = tangent_frame(center['gps_traj'],center['road_traj'],geometry,scale)
    gap, reset = continuity(np.repeat(support['segment_indices'],lengths),support['timestamps_s'],decoder.cadence)
    return x, center['gps_traj'], basis, torch.from_numpy(gap), torch.from_numpy(reset)


@torch.no_grad()
def sample_heads(models, row, saved, features, scale):
    x,center,basis,gap,reset = features
    seed = int.from_bytes(hashlib.sha256(f'{DETAIL_SAMPLE_SEED}|{row["traj_id"]}'.encode()).digest()[:8],'little') >> 1
    for kind,head in models.items():
        started = time.monotonic()
        rng = torch.Generator().manual_seed(seed)
        if kind=='flow':
            values, _, mask = flow_batch(x,x.new_zeros((len(x),2)),reset)
            draw = head.integrate(values,torch.randn((*mask.shape,2),generator=rng),mask)[mask]
        else:
            mean,sigma = head(x)
            draw = head.sample(mean,sigma,gap,reset,rng)
        gps = center + np.einsum('pij,pi->pj',basis,draw.numpy()*OFFSET_SCALE_M)/scale
        if gps.shape!=np.asarray(saved['gps_traj']).shape or not np.isfinite(gps).all() or (np.abs(gps)>[180,90]).any():
            raise ValueError('Detail sampling altered point support or emitted invalid coordinates')
        sample = gps.tolist()
        yield kind, dict(saved,gps_traj=sample,
                         decode_seconds=saved['decode_seconds'] + time.monotonic() - started)


def lateral_stats(rows, geometry, scale):
    gps, road_ids, reset = [], [], []
    for r in rows:
        if r.get('status','decoded') != 'decoded':
            continue
        ids = np.asarray(r['road_traj'])
        gps.append(np.asarray(r['gps_traj']))
        road_ids.append(ids)
        reset.append(np.r_[True,(np.diff(ids)!=0)|(np.diff(r['timestamps_s'])<=0)])
    lateral = projected_lateral(np.concatenate(gps),np.concatenate(road_ids),geometry,scale)
    return lateral, lateral_acf(lateral,np.concatenate(reset))


def width_score(result, rows, truth, roads, geometry, scale):
    values, corr = lateral_stats(rows,geometry,scale)
    ref, ref_corr, ref_pr = truth
    error = {lag:None if item['correlation'] is None or corr[lag]['correlation'] is None
             else abs(item['correlation']-corr[lag]['correlation'])
             for lag,item in ref_corr.items()}
    live = [r for r in rows if r.get('status','decoded')=='decoded']
    pr = official.eval_gps2road_distance([r['gps_traj'] for r in live],[r['road_traj'] for r in live],roads)
    result.update(signed_lateral_wasserstein_m=float(wasserstein_distance(ref,values)),
        pr_wasserstein_unrounded_m=float(wasserstein_distance(ref_pr,pr)*1000),
        acf_reference=ref_corr,acf_generated=corr,acf_absolute_error=error)
    return result


def gate_values(result):
    return dict(acf1=result['acf_absolute_error']['1'],
        lateral=result['signed_lateral_wasserstein_m'],pr=result['pr_wasserstein_unrounded_m'],
        speed=result['physical']['speed_js_all_trips_extended'],
        stop=result['physical']['longest_stop_js_all_trips_extended'])


@torch.no_grad()
def execute(args, run):
    raw = PortablePredictions(args)
    model,source = native_assets(raw)
    required(raw.record,dict(variant='E3-c',task='given_route'))
    run['source_inference_run_sha256'] = args.inference_sha256
    decoded = checked_decoded(args.decode_run,args.decode_sha256,raw,source,run)
    city = raw.record['city']
    heads = load_heads(args,raw,model)
    norm,mbr = source['prepared']['normalization'],source['cfg']['mbr']
    file = source['data']/'rn/edge_info.csv'
    raw.evidence.check(file,source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(file)
    geometry = [np.asarray(shapely.from_wkt(wkt).coords) for wkt in roads.geometry]
    mid = (mbr['min_lat']+mbr['max_lat'])/2
    scale = RADIUS*np.pi/180*np.array([np.cos(np.deg2rad(mid)),1.])
    decoder = EmittedDecoder(model,roads,mbr,norm,variant='E3-c',city=city)
    for kind in HEADS:
        (args.output/kind).mkdir()
    run.update(city=city,phase='sample_generated_details',source_heads_sha256=args.heads_sha256,
               source_decode_run_sha256=args.decode_sha256,requested=decoded['completed_samples'],
               meter_scale=scale.tolist(),normalization=norm,shards={k:[] for k in HEADS})
    baseline = []
    for i,(chunk,spec) in enumerate(zip(raw.chunks(),decoded['shards'],strict=True)):
        raw.evidence.check(spec['path'],spec['sha256'])
        original = pq.read_table(spec['path'])
        if original.num_rows!=len(chunk) or not original.schema.equals(DECODE_SCHEMA,check_metadata=False):
            raise ValueError('Expected aligned original Cartesian decode shard')
        arms = {k:[] for k in HEADS}
        for row,saved in zip(chunk,original.to_pylist(),strict=True):
            validate_decoded_support(saved,row,num_roads=len(roads),city=city,variant='E3-c')
            baseline.append(saved)
            if saved['status']!='decoded':
                for values in arms.values():
                    values.append(saved)
                continue
            features = capture_generated(decoder,row,saved,geometry,scale)
            for kind,sample in sample_heads(heads,row,saved,features,scale):
                arms[kind].append(sample)
        for kind,values in arms.items():
            path = args.output/kind/f'chunk_{i:06d}.parquet'
            write_prediction_shard(path,values,DECODE_SCHEMA)
            run['shards'][kind].append(dict(path=str(path),rows=len(values),sha256=sha256(path)))
        run['processed'] = len(baseline)
        dump_json(args.output/'run.json',run)
        print(f'Generated details for {len(baseline)} of {run["requested"]} requested trips',flush=True)
    if len(baseline)!=decoded['completed_samples'] or raw.audit!=decoded['prediction_audit']:
        raise ValueError('Full generated population did not reproduce the authenticated input audit')

    # Reference GPS are consumed only after all prediction bytes are written.
    run['phase'] = 'score_sealed_generated_details'
    dump_json(args.output/'run.json',run)
    references = reference_rows(source,'validation')
    ref, ref_corr = lateral_stats(references,geometry,scale)
    ref_pr = official.eval_gps2road_distance([r['gps_traj'] for r in references],
                                            [r['road_traj'] for r in references],roads)
    truth = (ref,ref_corr,ref_pr)
    result = {}
    for kind in ('cartesian',*HEADS):
        rows = baseline
        if kind!='cartesian':
            rows = []
            for spec in run['shards'][kind]:
                raw.evidence.check(spec['path'],spec['sha256'])
                rows.extend(pq.read_table(spec['path']).to_pylist())
        score = score_generated_population(references,rows,roads,city)
        if score['decoded_samples']!=decoded['decoded_samples'] or score['failure_reasons']!=decoded['failures']:
            raise ValueError('Full generated coverage or failure denominators changed between heads')
        result[kind] = width_score(score,rows,truth,roads,geometry,scale)
        print(json.dumps(dict(head=kind,**gate_values(result[kind]))),flush=True)
    gate = compare(gate_values(result['ar1']),gate_values(result['flow']),GATE['improve'],GATE['protect'])
    metrics = dict(arms=result,flow_vs_ar1_generated=gate,scope='Same emitted tokens, supports and failures; independently fitted frozen heads; holdout VAL distribution comparison.',
        alignment='ACF is point-index lag without crossing a hop to a different assigned road or a repeated timestamp, independently on each population.',
        decode_time_convention='Original measured Cartesian decode plus CPU draw/reconstruction elapsed per valid trip.',
        pointwise_rmse_applicable=False,formal_hypothesis_result=False)
    dump_json(args.output/'metrics.json',metrics)
    pin(raw.evidence,source['evidence'].hashes)
    raw.evidence.recheck()
    run.update(phase='completed',metrics_sha256=sha256(args.output/'metrics.json'),
               source_sha256=raw.evidence.hashes,qualified_generation_pairs=decoded['decoded_samples'],
               flow_vs_ar1_generated=gate)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inference-run','sft-verification','snapshot','decode-run','heads-run','output'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('inference-sha256','sft-verification-sha256','snapshot-sha256','decode-sha256','heads-sha256'):
        p.add_argument('--'+name,required=True)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('CPU-only frozen generation scoring')
    args.output,args.heads_run=owned(args.output),owned(args.heads_run)
    git=revision()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    hashes={k:sha256(ROOT/k) for k in sorted(set(code_paths(__file__))|TRAIN_EXTRAS)}
    run=dict(kind='stage3_e_detail_pilot10_generation',status='running',phase='authenticate',
        seed=42,detail_sample_seed=DETAIL_SAMPLE_SEED,gate_definition=GATE,training_steps=0,
        inference_gpu_hours=0,test_dispatch_allowed=False,formal_hypothesis_result=False,
        git_revision=git,source_code_sha256=hashes,started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',run)
    try:
        execute(args,run)
        if any(sha256(ROOT/k)!=v for k,v in hashes.items()):
            raise ValueError('E-detail generation code changed')
        run['status']='completed'
    except BaseException:
        run.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        run['finished_utc']=datetime.now(timezone.utc).isoformat()
        dump_json(args.output/'run.json',run)


if __name__=='__main__':
    main()
