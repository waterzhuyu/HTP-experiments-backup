"""Authenticate saved Pilot10 GPS support/accounting; no reference or decoder replay."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT
from .stage2_generation_decode import InvalidGeneration,MAX_POINTS
from .stage2_generation_metrics import trajectory_arrays
from .stage2_pilot10_generation_decode_run import DECODE_SCHEMA,SOURCES as DECODE_SOURCES,TIME_SUPPORT
from .stage2_generation_decode import emitted_support
from .stage2_codec import parse_segments
from .stage2_pilot10_inference_source import POLICY
from .stage2_pilot10_prediction_source import Pilot10PredictionSource
from .stage2_pilot10_sft_source import pin_owned_files
from .stage2_pilot10_task_corpus import pin,verify_code


def validate_decoded_support(row,raw,*,num_roads,city,variant):
    for k in ['traj_id','stopped_on_eos','hit_generation_cap','generated_tokens']:
        if row[k]!=raw[k]:raise ValueError('Pilot10 decoded identity/termination differs from emitted output')
    t=row['decode_seconds']
    if type(t) not in [int,float] or not math.isfinite(t) or t<0:raise ValueError('Invalid Pilot10 decode time')
    invalid=row['status']=='invalid_generation'
    if invalid:
        if (not isinstance(row['failure_reason'],str) or not row['failure_reason'] or any(row[k] is not None for k in
                ['gps_traj','road_traj','timestamps_s','duplicate_time_intervals','segment_road_agreement'])):
            raise ValueError('Invalid Pilot10 output requires reason and null arrays')
    elif row['status']!='decoded' or row['failure_reason'] is not None:raise ValueError('Unknown Pilot10 decode status/reason')
    emitted={k:raw[k] for k in ['traj_id','answer_text','given_route','stopped_on_eos','hit_generation_cap']}
    try: support=emitted_support(emitted,variant=variant,num_roads=num_roads,cadence_seconds=10. if city=='chengdu' else 15.)
    except InvalidGeneration as error:
        if not invalid or row['failure_reason']!=str(error):raise ValueError('Malformed Pilot10 output repaired or misclassified') from error
        return
    if invalid:
        if row['failure_reason'] not in ['nonfinite_token_conditioned_decoder','invalid_decoded_geographic_coordinate']:
            raise ValueError('Unexplained valid-token Pilot10 decode failure')
        return
    gps,roads,times=trajectory_arrays(row,num_roads)
    if (len(gps)!=support['generated_point_count'] or not np.array_equal(times,support['timestamps_s'])
            or row['duplicate_time_intervals']!=support['duplicate_time_intervals']):
        raise ValueError('Pilot10 point/time support differs from emitted durations')
    if variant=='E3-a':
        if row['segment_road_agreement'] is not None:raise ValueError('E3-a has no segment-road support')
    else:
        segments=parse_segments(raw['answer_text'],variant=variant,num_roads=num_roads,given_route=raw['given_route'])
        packets=[segments[int(j)].roads for j,n in zip(support['segment_indices'],support['point_lengths'],strict=True) for _ in range(int(n))]
        expected=float(np.mean([int(road) in packet for road,packet in zip(roads,packets,strict=True)]))
        if row['segment_road_agreement']!=expected:raise ValueError('Pilot10 emitted-segment road agreement differs')



class Pilot10DecodedSource:
    def __init__(self,path,*,inference_run,sft_run,sft_verification,inputs,cap_populations):
        self.path=Path(path).resolve();self.audit=None
        if not self.path.is_relative_to(ROOT/'artifacts'):raise ValueError('Owned pilot10 decoded artifact required')
        if inputs.get('task')!='given_route':raise ValueError('Pilot10 GPS source requires given_route')
        initial=json.loads((self.path/'run.json').read_text())
        self.raw=Pilot10PredictionSource(inference_run,sft_run=sft_run,sft_verification=sft_verification,
            inputs=inputs,cap_populations=cap_populations)
        raw=self.raw;m=raw.record;e=raw.evidence;n=len(raw.population);city=inputs['city']
        expected=dict(kind='stage2_pilot10_generated_gps_decode',status='completed',seed=42,device='cpu',cpu_threads=1,gpu_hours=0,
            experiment_id=self.path.name,inference_run=str(Path(inference_run).resolve()),
            sft_run=str(Path(sft_run).resolve()),verification=str(Path(sft_verification).resolve()),
            expected_inputs=inputs,cap_populations=cap_populations,population_policy=POLICY,data_fraction=.1,
            city=city,variant=inputs['variant'],task='given_route',split='validation',requested_unique_samples=n,completed_samples=n,
            selected_unique_coverage=True,decoder_batch_size=1,max_generated_points=MAX_POINTS,time_support=TIME_SUPPORT,
            cadence_seconds=10. if city=='chengdu' else 15.,inference_seconds=m['inference_seconds'],test_dispatch_allowed=False,
            full_dispatch_allowed=False,actual_budget_matched=False,formal_hypothesis_result=False,
            normalization_fit_scope='selected TRAIN only',normalization=raw.source.source['prepared']['normalization'],
            source_inference_id=m['experiment_id'],source_inference_git=m['git_revision'],
            source_inference_run_sha256=e.hashes[str(raw.path/'run.json')],source_corpus=str(raw.source.corpus.path),
            model_provenance=m['model_provenance'])
        if any(type(initial.get(k)) is not type(v) or initial[k]!=v for k,v in expected.items()):
            raise ValueError('Own complete pilot10 decode with exact source/settings required')
        if any(initial['source_sha256'].get(k)!=v for k,v in e.hashes.items()):raise ValueError('Pilot10 decode source chain differs')
        pin(e,initial['source_sha256']);verify_code(initial,e,DECODE_SOURCES)
        self.record=e.record(self.path/'run.json')
        if self.record!=initial:raise ValueError('Pilot10 decoded manifest changed during authentication')
        r=self.record
        if len(r['shards'])!=math.ceil(n/1024):raise ValueError('Incomplete Pilot10 decoded shard schedule')
        names=set()
        for i,s in enumerate(r['shards']):
            name=f'predictions/chunk_{i:06d}.parquet';names.add(name)
            if (Path(s['path']).resolve()!=self.path/name or s['rows']!=min(1024,n-i*1024)
                    or r['output_sha256'].get(name)!=s['sha256']):raise ValueError('Pilot10 decoded shard identity differs')
        if set(r['output_sha256'])!=names:raise ValueError('Unexpected Pilot10 decode outputs')
        pin_owned_files(e,self.path,{**r['output_sha256'],'run.json':e.hashes[str(self.path/'run.json')]})
        self.evidence=e;e.recheck()

    def chunks(self):
        r=self.record;statuses=Counter();failures=Counter();points=zero=0;seconds=0.
        for s,originals in zip(r['shards'],self.raw.chunks(),strict=True):
            self.evidence.check(s['path'],s['sha256']);table=pq.read_table(s['path'])
            if not table.schema.equals(DECODE_SCHEMA,check_metadata=False) or table.num_rows!=s['rows']:
                raise ValueError('Pilot10 decoded schema/count differs')
            rows=table.to_pylist()
            for row,original in zip(rows,originals,strict=True):
                validate_decoded_support(row,original,num_roads=self.raw.source.source['cfg']['num_roads'],city=r['city'],variant=r['variant'])
                statuses[row['status']]+=1;seconds+=row['decode_seconds']
                if row['status']=='decoded':points+=len(row['gps_traj']);zero+=row['duplicate_time_intervals']
                else:failures[row['failure_reason']]+=1
            yield rows
        n=len(self.raw.population)
        measured=dict(completed_samples=sum(statuses.values()),statuses=dict(statuses),failures=dict(failures),
            decoded_samples=statuses['decoded'],valid_generation_coverage=statuses['decoded']/n,
            generated_points=points,duplicate_time_intervals=zero,prediction_audit=self.raw.audit)
        t=r.get('decode_seconds')
        if (self.raw.audit is None or any(r.get(k)!=v for k,v in measured.items()) or sum(statuses.values())!=n
                or type(t) not in [int,float] or not math.isfinite(t) or not math.isclose(t,seconds,rel_tol=1e-12,abs_tol=1e-6)):
            raise ValueError('Pilot10 decode terminal population/accounting differs')
        self.evidence.recheck()
        self.audit=dict(rows=n,raw_prediction_audit=self.raw.audit,emitted_support_and_accounting_verified=True,
            limitation='Immutable saved GPS/support/road agreement/accounting verified; decoder numerical output and reported numerical failures are not independently replayed.')
