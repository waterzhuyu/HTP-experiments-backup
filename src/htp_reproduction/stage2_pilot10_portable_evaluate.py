"""Authenticate portable VAL output and evaluate it on the source-data host."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from transformers import GenerationConfig

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_destination_evaluate import evaluate_rows
from .stage2_generation_decode import EmittedDecoder
from .stage2_generation_decode_run import DECODE_SCHEMA, decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import BATCH_SIZE, InferencePopulation, generation_config, write_prediction_shard
from .stage2_pilot10_decoded_source import validate_decoded_support
from .stage2_pilot10_destination_evaluate import SOURCES as DEST_SOURCES, selected_evaluation_labels
from .stage2_pilot10_generation_evaluate import SOURCES as GEN_SOURCES, reference_rows
from .stage2_pilot10_inference_run import DESTINATION_POLICY
from .stage2_pilot10_model_source import load_terminal_pilot10
from .stage2_pilot10_portable_inference import SOURCES as INFERENCE_SOURCES, common_cap
from .stage2_pilot10_portable_sft_run import BASE_MODEL, certified_train_inputs, owned
from .stage2_pilot10_prediction_source import Pilot10PredictionSource
from .stage2_pilot10_sft_source import pin_owned_files
from .stage2_pilot10_task_corpus import pin, verify_code
from .verify_stage2_pilot10_portable_sft import SOURCES as TERMINAL_SOURCES

SOURCES=sorted(set(INFERENCE_SOURCES+GEN_SOURCES+DEST_SOURCES+[str(Path(__file__).resolve().relative_to(ROOT))]))


def required(record, fields):
    for key,value in fields.items():
        if type(record.get(key)) is not type(value) or record[key]!=value:
            raise ValueError(f'Unexpected artifact field: {key}')


def model_certificate(path,digest,run,inputs,tokenizer,evidence):
    if digest!=run['terminal_verification_sha256'] or path!=Path(run['verification']):
        raise ValueError('Bound terminal path and digest required')
    evidence.check(path,digest)
    terminal=json.loads(path.read_bytes())
    required(terminal,dict(kind='stage2_pilot10_portable_sft_terminal',status='passed',
        city=run['city'],variant=run['variant'],task=run['task'],seed=42,device='cpu',
        test_dispatch_allowed=False,sft_run=run['sft_run'],source_run_sha256=run['source_sft_run_sha256'],
        source_experiment_id=Path(run['sft_run']).name,source_git_revision=run['source_sft_git_revision']))
    if terminal['artifact_sha256'].get(str(Path(run['sft_run'])/'run.json'))!=run['source_sft_run_sha256']:
        raise ValueError('Terminal did not verify exact training run bytes')
    audit=terminal['training_audit']
    required(audit,dict(optimizer_layout_verified=True,final_adapter_equals_epoch2=True,
        canonical_train_visits=2*inputs['selected_train_rows']))
    probe=terminal['synthetic_probe']
    required(probe,dict(finite_logits=True,no_real_trip_or_target_input=True,
        vocabulary_size=len(tokenizer),cache_sequence_length=probe['tokens']))
    if probe['tokens']<1:
        raise ValueError('Empty terminal probe')
    for name,digest in terminal['artifact_sha256'].items():
        if run['source_sha256'].get(name)!=digest:
            raise ValueError('Inference did not retain its producer-side terminal bindings')
    verify_code(terminal,evidence,TERMINAL_SOURCES)
    return terminal


def shard_names(record,path,n,*,journal):
    if len(record['shards'])!=math.ceil(n/1024):
        raise ValueError('Incomplete selected prediction shard schedule')
    names={'batches.jsonl'} if journal else set()
    for i,item in enumerate(record['shards']):
        name=f'predictions/chunk_{i:06d}.parquet'
        names.add(name)
        if (item['path']!=str(path/name)
                or item['rows']!=min(1024,n-i*1024)
                or record['output_sha256'].get(name)!=item['sha256']):
            raise ValueError('Shard path/count/SHA differs')
    if set(record['output_sha256'])!=names:
        raise ValueError('Unexpected output files')


class _FrozenPredictionTokenizer:
    def __init__(self, tokenizer):
        # FastTokenizer.__len__ rebuilds the complete loaded vocabulary.
        # Predicted ID validation only needs its immutable size and decoder.
        self._vocabulary_size = len(tokenizer)
        self.decode = tokenizer.decode

    def __len__(self):
        return self._vocabulary_size


class PortablePredictions(Pilot10PredictionSource):
    """Reuse original per-row raw checks with an independently bound transported producer."""
    def __init__(self,args):
        self.path=owned(args.inference_run)
        self.audit=None
        p=self.path/'run.json'
        if sha256(p)!=args.inference_sha256:
            raise ValueError('Inference run transfer SHA differs')
        run=json.loads(p.read_bytes())
        required(run,dict(kind='stage2_pilot10_portable_inference',experiment_id=self.path.name,
            status='completed',seed=42,split='validation',data_fraction=.1,population_policy=POLICY,
            test_dispatch_allowed=False,full_dispatch_allowed=False,actual_budget_matched=False,
            formal_hypothesis_result=False,selected_unique_coverage=True,batch_size=BATCH_SIZE,
            transfer_manifest_sha256=args.snapshot_sha256))
        opts=SimpleNamespace(city=run['city'],variant=run['variant'],task=run['task'],
            snapshot=args.snapshot,snapshot_sha256=args.snapshot_sha256)
        inputs={}
        corpus,_,tokenizer,_=certified_train_inputs(opts,inputs)
        e=corpus.evidence
        keys=('tokenizer_run','population_manifest','encoded','corpus','verification','matching','labels')
        expected={k:inputs[k] for k in keys}|dict(city=run['city'],variant=run['variant'],task=run['task'])
        n=inputs['task_counts']['validation']
        required(run,dict(expected_inputs=expected,source_corpus=str(corpus.path),
            source_task_run_sha256=inputs['source_task_run_sha256'],model_provenance=inputs['model_provenance'],
            context_capacity=corpus.record['context_capacity'],requested_unique_samples=n,completed_samples=n))
        if any(run['source_sha256'].get(name)!=digest for name,digest in e.hashes.items()):
            raise ValueError('Local verified task/source data differ from inference')
        model_certificate(owned(args.sft_verification),args.sft_verification_sha256,run,inputs,tokenizer,e)
        verify_code(run,e,INFERENCE_SOURCES)
        e.check(p,args.inference_sha256)
        cap,details=common_cap(args.snapshot,args.snapshot_sha256,e) if opts.task=='given_route' else (1,None)
        required(run,dict(max_new_tokens=cap,cap_derivation=details))
        base=GenerationConfig.from_pretrained(BASE_MODEL,local_files_only=True)
        if base.to_dict()!=run['inherited_base_generation_config']:
            raise ValueError('Base generation config differs')
        if opts.task=='given_route':
            required(run,dict(generation_config=generation_config(SimpleNamespace(generation_config=base),tokenizer,cap).to_dict()))
        else:
            required(run,dict(classification_policy=DESTINATION_POLICY))
        shard_names(run,self.path,n,journal=True)
        pin_owned_files(e,self.path,{**run['output_sha256'],'run.json':args.inference_sha256})
        self.record=run
        self.evidence=e
        self.tokenizer=_FrozenPredictionTokenizer(tokenizer)
        self.source=SimpleNamespace(source=corpus.source)
        self.population=InferencePopulation(corpus,'validation')
        e.recheck()


def native_assets(raw):
    r=raw.record
    args=r['expected_inputs']
    model,source,proof=load_terminal_pilot10(Path(args['tokenizer_run']),city=r['city'],variant=r['variant'],
        manifest_path=Path(args['population_manifest']))
    if (proof!=r['model_provenance'] or source['normalization_fit_scope']!='selected TRAIN only'
            or source['prepared']['normalization']!=source['population']['normalization']
            or not np.array_equal(source['ids']['validation'],raw.population.ids)):
        raise ValueError('Own tokenizer and selected native population required')
    if model.training or any(p.device.type!='cpu' or p.dtype!=torch.float32 or p.requires_grad for p in model.parameters()):
        raise ValueError('Frozen CPU tokenizer required')
    pin(raw.evidence,source['evidence'].hashes)
    return model,source


def decode(raw,output,record,model,source):
    r=raw.record
    if r['task']!='given_route':
        raise ValueError('Given-route predictions are required for GPS decode')
    road_file=source['data']/'rn/edge_info.csv'
    raw.evidence.check(road_file,source['prepared']['source_sha256']['rn/edge_info.csv'])
    norm=source['prepared']['normalization']
    decoder=EmittedDecoder(model,pd.read_csv(road_file),source['cfg']['mbr'],norm,variant=r['variant'],city=r['city'])
    folder=output/'predictions'
    folder.mkdir()
    statuses=Counter()
    reasons=Counter()
    points=zero=0
    elapsed=0.
    shards=[]
    for index,chunk in enumerate(raw.chunks()):
        rows=[decode_row(row,decoder) for row in chunk]
        for row in rows:
            statuses[row['status']]+=1
            elapsed+=row['decode_seconds']
            if row['status']=='decoded':
                points+=len(row['gps_traj'])
                zero+=row['duplicate_time_intervals']
            else:
                reasons[row['failure_reason']]+=1
        p=folder/f'chunk_{index:06d}.parquet'
        write_prediction_shard(p,rows,DECODE_SCHEMA)
        shards.append(dict(path=str(p),rows=len(rows),sha256=sha256(p)))
    n=len(raw.population)
    if raw.audit is None or sum(statuses.values())!=n:
        raise ValueError('Incomplete decoded VAL')
    record.update(shards=shards,output_sha256={str(p.relative_to(output)):sha256(p) for p in folder.iterdir()},
        statuses=dict(statuses),failures=dict(reasons),normalization=norm,normalization_fit_scope='selected TRAIN only',
        completed_samples=n,decoded_samples=statuses['decoded'],valid_generation_coverage=statuses['decoded']/n,
        generated_points=points,duplicate_time_intervals=zero,decode_seconds=elapsed,
        prediction_audit=raw.audit,time_support='Public cadence and emitted trajectory grammar only')


def checked_decoded(path,expected_sha,raw,source,record):
    path=owned(path)
    e=raw.evidence
    file=path/'run.json'
    e.check(file,expected_sha)
    d=json.loads(file.read_bytes())
    required(d,dict(kind='stage2_pilot10_portable_decode',status='completed',experiment_id=path.name,
        city=raw.record['city'],variant=raw.record['variant'],task='given_route',split='validation',
        source_inference_run_sha256=record['source_inference_run_sha256'],
        completed_samples=len(raw.population),normalization=source['prepared']['normalization'],
        normalization_fit_scope='selected TRAIN only',test_dispatch_allowed=False))
    verify_code(d,e,SOURCES)
    shard_names(d,path,len(raw.population),journal=False)
    pin_owned_files(e,path,{**d['output_sha256'],'run.json':expected_sha})
    record.update(source_decode_run_sha256=expected_sha,source_decode_id=path.name)
    return d


def score_decoded(raw,source,d):
    statuses=Counter()
    failures=Counter()
    elapsed=0.
    n=source['cfg']['num_roads']
    for chunk,s in zip(raw.chunks(),d['shards'],strict=True):
        raw.evidence.check(s['path'],s['sha256'])
        table=pq.read_table(s['path'])
        if not table.schema.equals(DECODE_SCHEMA,check_metadata=False) or table.num_rows!=s['rows']:
            raise ValueError('Unexpected decoded schema')
        for row,original in zip(table.to_pylist(),chunk,strict=True):
            validate_decoded_support(row,original,num_roads=n,city=d['city'],variant=d['variant'])
            statuses[row['status']]+=1
            elapsed+=row['decode_seconds']
            if row['status']!='decoded':
                failures[row['failure_reason']]+=1
            yield row
    if (raw.audit!=d['prediction_audit'] or dict(statuses)!=d['statuses'] or dict(failures)!=d['failures']
            or not math.isclose(elapsed,d['decode_seconds'],rel_tol=1e-12,abs_tol=1e-6)):
        raise ValueError('Decode support or accounting disagrees with terminal')


def score(args,raw,source,record):
    if raw.record['task']=='destination':
        if args.decode_run is not None:
            raise ValueError('Destination has no GPS decode')
        # Exhaust authentication before accessing endpoint labels.
        chunks=list(raw.chunks())
        labels=Path(raw.record['expected_inputs']['labels'])
        targets,reps,unseen=selected_evaluation_labels(labels,source)
        if not np.array_equal(targets.traj_ids,raw.population.ids):
            raise ValueError('Label/prediction IDs differ')
        metrics=evaluate_rows(chunks,targets,reps)
        record['train_unseen_target_rows']=unseen
    else:
        if args.decode_run is None or args.decode_sha256 is None:
            raise ValueError('Completed bound GPS production decode required')
        d=checked_decoded(args.decode_run,args.decode_sha256,raw,source,record)
        if sum(len(chunk) for chunk in raw.chunks())!=len(raw.population):
            raise ValueError('Incomplete raw population before opening references')
        refs=reference_rows(source,'validation')
        road=source['data']/'rn/edge_info.csv'
        raw.evidence.check(road,source['prepared']['source_sha256']['rn/edge_info.csv'])
        metrics=score_generated_population(refs,score_decoded(raw,source,d),pd.read_csv(road),raw.record['city'])
        if metrics['requested_samples']!=len(raw.population) or metrics['decoded_samples']!=d['decoded_samples']:
            raise ValueError('Metrics denominator differs from decode')
    if raw.audit is None:
        raise ValueError('Prediction validation must be exhausted')
    pin(raw.evidence,source['evidence'].hashes)
    dump_json(args.output/'metrics.json',metrics)
    record.update(metrics=metrics,metrics_sha256=sha256(args.output/'metrics.json'),prediction_audit=raw.audit)


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('inference-run','sft-verification','snapshot','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('inference-sha256','sft-verification-sha256','snapshot-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--mode',choices=('decode','score'),required=True)
    parser.add_argument('--decode-run',type=Path)
    parser.add_argument('--decode-sha256')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        parser.error('CPU decode/scoring requires no visible GPU')
    torch.set_num_threads(1)
    args.output=owned(args.output)
    git=revision()
    hashes={n:sha256(ROOT/n) for n in SOURCES}
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    record=dict(kind='stage2_pilot10_portable_'+args.mode,status='running',experiment_id=args.output.name,
        split='validation',device='cpu',gpu_hours=0,seed=42,data_fraction=.1,population_policy=POLICY,
        test_dispatch_allowed=False,full_dispatch_allowed=False,formal_hypothesis_result=False,
        actual_budget_matched=False,git_revision=git,source_code_sha256=hashes,started_utc=now(),
        source_inference_run_sha256=args.inference_sha256,inference_run=str(owned(args.inference_run)),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',record)
    try:
        raw=PortablePredictions(args)
        model,source=native_assets(raw)
        record.update(**{k:raw.record[k] for k in ('city','variant','task','model_provenance','inference_seconds',
            'mean_inference_seconds_per_trip','max_new_tokens')})
        if args.mode=='decode':
            decode(raw,args.output,record,model,source)
        else:
            del model
            score(args,raw,source,record)
        raw.evidence.recheck()
        if any(sha256(ROOT/n)!=h for n,h in hashes.items()):
            raise ValueError('Scoring code changed during execution')
        record.update(status='completed',source_sha256=raw.evidence.hashes.copy(),
            verification_scope='Local prediction bytes, IDs and outputs rechecked; training checkpoint audit inherited from producer terminal')
    except BaseException:
        record.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
        dump_json(args.output/'run.json',record)


if __name__=='__main__':
    main()
