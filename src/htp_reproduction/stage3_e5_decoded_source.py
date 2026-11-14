"""Authenticate saved E5 GPS support/accounting; no reference or decoder replay."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT
from .stage2_generation_decode import InvalidGeneration,MAX_POINTS
from .stage2_generation_metrics import trajectory_arrays
from .stage3_e5_generation_decode_run import DECODE_SCHEMA,SOURCES as DECODE_SOURCES,TIME_SUPPORT
from .stage3_e5_io import emitted_e5_support
from .stage3_e5_prediction_source import E5PredictionSource
from .stage3_e5_sft_source import pin_owned_files
from .stage3_e5_task_corpus import pin_hashes


def validate_decoded_support(row,raw,*,num_roads,city):
    for k in ['traj_id','stopped_on_eos','hit_generation_cap','generated_tokens']:
        if row[k]!=raw[k]:raise ValueError('E5 decoded identity/termination differs from emitted output')
    t=row['decode_seconds']
    if type(t) not in [int,float] or not math.isfinite(t) or t<0:raise ValueError('Invalid E5 decode time')
    invalid=row['status']=='invalid_generation'
    if invalid:
        if (not isinstance(row['failure_reason'],str) or not row['failure_reason'] or any(row[k] is not None for k in
                ['gps_traj','road_traj','timestamps_s','duplicate_time_intervals','segment_road_agreement'])):
            raise ValueError('Invalid E5 output requires reason and null arrays')
    elif row['status']!='decoded' or row['failure_reason'] is not None:raise ValueError('Unknown E5 decode status/reason')
    emitted={k:raw[k] for k in ['traj_id','answer_text','given_route','stopped_on_eos','hit_generation_cap']}
    try: support=emitted_e5_support(emitted,num_roads=num_roads,cadence_seconds=10. if city=='chengdu' else 15.)
    except InvalidGeneration as error:
        if not invalid or row['failure_reason']!=str(error):raise ValueError('Malformed E5 output repaired or misclassified') from error
        return
    if invalid:
        if row['failure_reason'] not in ['nonfinite_token_conditioned_decoder','invalid_decoded_geographic_coordinate']:
            raise ValueError('Unexplained valid-token E5 decode failure')
        return
    gps,roads,times=trajectory_arrays(row,num_roads)
    if (len(gps)!=support['generated_point_count'] or not np.array_equal(times,support['timestamps_s'])
            or row['duplicate_time_intervals']!=support['duplicate_time_intervals']):
        raise ValueError('E5 point/time support differs from emitted durations')
    expected=np.repeat(support['roads'][support['segment_indices']],support['point_lengths'])
    if row['segment_road_agreement']!=float(np.mean(roads==expected)):
        raise ValueError('E5 emitted-segment road agreement differs')


class E5DecodedSource:
    def __init__(self,path,*,city,tokenizer_run,rule_name,rules_config,paired_protocol):
        self.path=Path(path).resolve();self.audit=None
        if not self.path.is_relative_to(ROOT/'artifacts'):raise ValueError('Owned E5 decoded artifact required')
        initial=json.loads((self.path/'run.json').read_text())
        self.raw=E5PredictionSource(initial['inference_run'],city=city,task='given_route',tokenizer_run=tokenizer_run,
            rule_name=rule_name,rules_config=rules_config,paired_protocol=paired_protocol)
        raw=self.raw;m=raw.record;e=raw.evidence;n=len(raw.population)
        expected=dict(kind='stage3_e5_full_generated_gps_decode',status='completed',seed=42,device='cpu',cpu_threads=1,gpu_hours=0,
            city=city,variant='E5',task='given_route',split=m['split'],requested_unique_samples=n,completed_samples=n,
            full_unique_coverage=True,decoder_batch_size=1,max_generated_points=MAX_POINTS,time_support=TIME_SUPPORT,
            cadence_seconds=10. if city=='chengdu' else 15.,inference_seconds=m['inference_seconds'],test_dispatch_allowed=False,
            source_inference_id=m['experiment_id'],source_inference_git=m['git_revision'],
            source_inference_run_sha256=e.hashes[str(raw.path/'run.json')],source_corpus=str(raw.source.source['corpus']),
            **{k:m[k] for k in ['rule_name','rule','model_provenance','tokenizer_run','paired_protocol','rules_config']})
        if (any(initial.get(k)!=v for k,v in expected.items()) or set(initial.get('source_code_sha256',{}))!=set(DECODE_SOURCES)):
            raise ValueError('Own complete E5 decode with exact source/rule/settings required')
        if any(initial['source_sha256'].get(k)!=v for k,v in e.hashes.items()):raise ValueError('E5 decode source chain differs')
        pin_hashes(e,initial['source_sha256']);pin_hashes(e,initial['source_code_sha256'],root=ROOT)
        self.record=e.record(self.path/'run.json')
        if self.record!=initial:raise ValueError('E5 decoded manifest changed during authentication')
        r=self.record
        if len(r['shards'])!=math.ceil(n/1024):raise ValueError('Incomplete E5 decoded shard schedule')
        names=set()
        for i,s in enumerate(r['shards']):
            name=f'predictions/chunk_{i:06d}.parquet';names.add(name)
            if (Path(s['path']).resolve()!=self.path/name or s['rows']!=min(1024,n-i*1024)
                    or r['output_sha256'].get(name)!=s['sha256']):raise ValueError('E5 decoded shard identity differs')
        if set(r['output_sha256'])!=names:raise ValueError('Unexpected E5 decode outputs')
        pin_owned_files(e,self.path,{**r['output_sha256'],'run.json':e.hashes[str(self.path/'run.json')]})
        self.evidence=e;e.recheck()

    def chunks(self):
        r=self.record;statuses=Counter();failures=Counter();points=zero=0;seconds=0.
        for s,originals in zip(r['shards'],self.raw.chunks(),strict=True):
            self.evidence.check(s['path'],s['sha256']);table=pq.read_table(s['path'])
            if not table.schema.equals(DECODE_SCHEMA,check_metadata=False) or table.num_rows!=s['rows']:
                raise ValueError('E5 decoded schema/count differs')
            rows=table.to_pylist()
            for row,original in zip(rows,originals,strict=True):
                validate_decoded_support(row,original,num_roads=self.raw.source.source['cfg']['num_roads'],city=r['city'])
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
            raise ValueError('E5 decode terminal population/accounting differs')
        self.evidence.recheck()
        self.audit=dict(rows=n,raw_prediction_audit=self.raw.audit,emitted_support_and_accounting_verified=True,
            limitation='Immutable saved GPS/support/road agreement/accounting verified; decoder numerical output and reported numerical failures are not independently replayed.')
