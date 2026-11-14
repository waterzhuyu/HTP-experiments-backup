"""Selected-VAL destination metrics with selected-TRAIN unseen-road support."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

from .common import ROOT,dump_json,revision,sha256
from .stage2_destination import DestinationTargets
from .stage2_destination_evaluate import evaluate_rows
from .stage2_pilot10_prediction_source import Pilot10PredictionSource,INFERENCE_SOURCES
from .stage2_pilot10_inference_source import source_arguments,expected_inputs,cap_manifests,POLICY
from .stage2_pilot10_task_corpus import load_targets

SOURCES=sorted(set(INFERENCE_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_pilot10_prediction_source','stage2_pilot10_destination_evaluate','stage2_destination_evaluate',
    'stage2_destination_labels','stage2_destination']]))


def selected_evaluation_labels(path,source):
    """Only called after completed prediction authentication. Never loads TEST arrays."""
    path=Path(path).resolve();e=source['evidence'];train=load_targets(path,'train',source)
    val=load_targets(path,'validation',source);record=e.record(path/'run.json')
    file=path/'validation_labels.npz';e.check(file,record['output_sha256'][file.name])
    with np.load(file,allow_pickle=False) as z:
        ids=z['traj_ids'];coords=z['lonlat'];roads=z['road_ids']
    n=source['parent_counts']['validation'];wanted=source['ids']['validation'];idx=np.searchsorted(ids,wanted)
    if (coords.shape!=(n,2) or np.any(idx>=n) or not np.array_equal(ids[idx],val.traj_ids)
            or not np.array_equal(roads[idx],val.road_ids)):
        raise ValueError('Selected endpoint identity/coordinate population differs')
    targets=DestinationTargets('validation',val.traj_ids,val.road_ids,coords[idx]).validate(source['cfg']['num_roads'])
    file=path/'road_midpoints_lonlat.npy';e.check(file,record['output_sha256'][file.name]);reps=np.load(file,allow_pickle=False)
    if reps.shape!=(source['cfg']['num_roads'],2) or not np.isfinite(reps).all():raise ValueError('Finite complete static road representatives required')
    support=np.bincount(train.road_ids,minlength=len(reps));unseen=int(np.sum(support[val.road_ids]==0))
    return targets,reps,unseen


def execute(a,r):
    if a.task!='destination':raise ValueError('Destination-only evaluator')
    source=Pilot10PredictionSource(a.inference_run,sft_run=a.sft_run,sft_verification=a.verification,
        inputs=expected_inputs(a),cap_populations=cap_manifests(a))
    m=source.record;e=source.evidence
    targets,reps,unseen=selected_evaluation_labels(a.labels,source.source.source)
    if not np.array_equal(targets.traj_ids,source.population.ids):raise ValueError('Selected label/prediction IDs differ')
    metrics=evaluate_rows(source.chunks(),targets,reps)
    if source.audit is None:raise ValueError('Prediction validation not exhausted')
    e.recheck()
    r.update(city=a.city,variant=a.variant,task='destination',split='validation',model_provenance=m['model_provenance'],
        source_inference_id=m['experiment_id'],source_inference_git=m['git_revision'],
        source_inference_run_sha256=e.hashes[str(source.path/'run.json')],metrics=metrics,prediction_audit=source.audit,
        selected_unique_coverage=len(source.population),train_unseen_target_rows=unseen,
        train_support_scope='Only fixed selected pilot10 TRAIN road labels; full-TRAIN support ignored',
        inference_seconds=m['inference_seconds'],mean_inference_seconds_per_trip=m['mean_inference_seconds_per_trip'],
        source_sha256=e.hashes.copy(),formal_hypothesis_result=False,actual_budget_matched=False,
        limitation='Selected VAL only; failed matching/unseen roads retained. No matched-budget or formal hypothesis result; reused labels inherit matching error.')


def main():
    p=argparse.ArgumentParser(description=__doc__);source_arguments(p)
    p.add_argument('--inference-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Pilot destination scoring must expose no GPU')
    if a.task!='destination' or a.labels is None or a.matching is None:p.error('Destination and own matching/labels required')
    a.output=a.output.resolve();a.inference_run=a.inference_run.resolve()
    if not a.output.is_relative_to(ROOT/'artifacts'):p.error('Evidence stays in authoritative artifacts')
    git=revision();start=time.monotonic();a.output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=a.output.name,kind='stage2_pilot10_destination_evaluation',status='running',git_revision=git,
        city=a.city,variant=a.variant,task='destination',expected_inputs=expected_inputs(a),cap_populations=cap_manifests(a),
        seed=42,population_policy=POLICY,data_fraction=.1,full_dispatch_allowed=False,test_dispatch_allowed=False,
        device='cpu',cpu_threads=1,gpu_hours=0,inference_run=str(a.inference_run),started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json',r)
    try:
        import torch
        torch.set_num_threads(1);execute(a,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Pilot destination evaluator source changed')
        r['status']='completed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(a.output/'run.json',r)


if __name__=='__main__':main()
