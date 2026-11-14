"""Independent selected-ID/input-support/text/SHA consumption of pilot exports.

Rebuilds observed input provenance and support, but does not rerun encoder/RQ.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_encode_run import new_summary, add_summary, codebook_statistics
from .stage3_e5_pilot10_encode_run import SOURCES
from .stage3_e5_pilot10_encoding import input_batches, input_contract, validate_row, load_model
from .stage3_e5_pilot10_cost import owned, cpu_slot
from .stage3_e5_pilot10_training import LAYOUTS, rule_for, no_live_output, code_paths, verify_code as verify_terminal_code
from dataclasses import asdict


def verify_code(record,evidence):
    if set(record.get('source_code_sha256',{}))!=set(SOURCES):
        raise ValueError('Exact encoding source inventory required')
    git=record.get('git_revision','')
    if not isinstance(git,str) or len(git)!=40 or any(c not in '0123456789abcdef' for c in git):
        raise ValueError('Producer Git revision required')
    for name,digest in record['source_code_sha256'].items():
        evidence.check(ROOT/name,digest)
        content=subprocess.check_output(['git','show',git+':'+name],cwd=ROOT)
        if hashlib.sha256(content).hexdigest()!=digest:raise ValueError('Encoding source differs from producer Git')


class E5Pilot10EncodedSource:
    def __init__(self,path,source,*,view,layout,expected_model_provenance,expected_model_terminal,matching=None):
        self.path=owned(path);no_live_output(self.path)
        self.source=source;self.view=view;self.layout=layout
        self.matching=None if matching is None else owned(matching)
        self.evidence=source['evidence'];original=self.evidence.hashes.copy()
        self.record=self.evidence.record(self.path/'run.json');r=self.record
        if (view not in {'full_native','prefix80'} or layout not in LAYOUTS
                or (view=='prefix80')!=(matching is not None)):
            raise ValueError('Explicit pilot layout/view/matching required')
        required=dict(kind='stage3_e5_pilot10_encoded_corpus',status='completed',city=source['city'],
            view=view,layout=layout,seed=42,population_policy=POLICY,data_fraction=.1,
            counts=source['counts'],num_roads=source['cfg']['num_roads'],device='cpu',cpu_threads=1,
            encoder_batch_size=1,full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
            population_manifest=str(source['population_manifest']),
            matching_path=None if self.matching is None else str(self.matching),
            selected_unique_coverage=sum(source['counts'].values()))
        if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in required.items()):
            raise ValueError('Exact complete selected10% encoding contract required')
        if (r.get('experiment_id')!=self.path.name or r.get('resolved_model_config')!=source['cfg']
                or set(r.get('splits',{}))!=set(SPLITS)):
            raise ValueError('Pilot run path/model config/TRAIN-VAL layout differs')
        rule=rule_for(layout)
        if (r.get('rule')!=(None if rule is None else asdict(rule))
                or r.get('model_terminal')!=expected_model_terminal):
            raise ValueError('Own E5 rule and CPU terminal certificate required')
        proof=r.get('model_provenance',{})
        if (proof!=expected_model_provenance or proof.get('kind')!='authenticated_e5_pilot10_tokenizer'
                or proof.get('city')!=source['city'] or proof.get('layout')!=layout):
            raise ValueError('Own authenticated pilot model provenance required')
        for name,digest in original.items():
            if r['source_sha256'].get(name)!=digest:raise ValueError('Export differs from caller model/data/manifest')
        verify_code(r,self.evidence)
        for name,digest in r['source_sha256'].items():self.evidence.check(name,digest)
        for split in SPLITS:
            m=r['splits'][split];n=source['counts'][split]
            if (m.get('status')!='completed' or m.get('selected_unique_coverage') is not True
                    or m.get('expected')!=n or m.get('summary',{}).get('samples')!=n
                    or len(m.get('chunks',[]))!=math.ceil(n/2048)):
                raise ValueError('All selected TRAIN/VAL shards required')

    def chunks(self,split):
        if split not in SPLITS:raise ValueError('Pilot consumer forbids TEST')
        expected=self.source['ids'][split].tolist();cursor=0;summary=new_summary()
        inputs=iter(input_batches(self.source,split,view=self.view,matching=self.matching))
        for i,chunk in enumerate(self.record['splits'][split]['chunks']):
            path=self.path/split/f'chunk_{i:06d}.jsonl'
            if Path(chunk['path']).resolve()!=path:raise ValueError('Encoded shard path differs')
            self.evidence.check(path,chunk['sha256'])
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            if len(rows)!=chunk['rows'] or len(rows)!=min(2048,len(expected)-cursor):
                raise ValueError('Encoded shard count/tail differs')
            if [r.get('traj_id') for r in rows]!=expected[cursor:cursor+2048]:
                raise ValueError('Encoded canonical identity/order differs')
            try:payload=next(inputs)
            except StopIteration:raise ValueError('Missing selected raw inputs') from None
            items=payload if self.view=='full_native' else list(zip(*payload,strict=True))
            if len(items)!=len(rows):raise ValueError('Selected input shard differs')
            for row,item in zip(rows,items,strict=True):
                validate_row(row,view=self.view,layout=self.layout,num_roads=self.source['cfg']['num_roads'])
                contract=input_contract(item,view=self.view,layout=self.layout,num_roads=self.source['cfg']['num_roads'])
                if any(k not in row or row[k]!=value for k,value in contract.items()):
                    raise ValueError('Exported identity/GPS fingerprint/observed support/failure differs from raw input')
            add_summary(summary,rows);cursor+=len(rows);yield rows
        if next(inputs,None) is not None or cursor!=len(expected):raise ValueError('Incomplete selected input coverage')
        summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
        if summary!=self.record['splits'][split]['summary']:raise ValueError('Replayed code/status/support accounting differs')
        # Do not let a freshly read input overwrite an earlier producer digest.
        for name,digest in self.record['source_sha256'].items():self.evidence.check(name,digest)
        self.evidence.recheck()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',required=True,choices=['chengdu','porto'])
    p.add_argument('--layout',required=True,choices=LAYOUTS)
    p.add_argument('--view',required=True,choices=['full_native','prefix80'])
    for name in ['tokenizer','manifest','cost-run','cost-terminal','model-terminal','encoded','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--matching',type=Path);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Explicit empty CUDA_VISIBLE_DEVICES required')
    if (a.view=='prefix80')!=(a.matching is not None):p.error('Matching required exactly for prefix80')
    torch.set_num_threads(1);git=revision();started=time.monotonic();output=owned(a.output)
    with cpu_slot():
        if 'pilot10' not in output.name:p.error('Independent pilot10 output ID required')
        output.mkdir(parents=True,exist_ok=False)
        record=dict(experiment_id=output.name,kind='stage3_e5_pilot10_encoding_terminal_verification',status='running',city=a.city,
            layout=a.layout,view=a.view,git_revision=git,seed=42,device='cpu',cpu_threads=1,
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
            source_code_sha256={n:sha256(ROOT/n) for n in code_paths(__file__)},
            started_utc=datetime.now(timezone.utc).isoformat(),formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
            full_dispatch_allowed=False,test_dispatch_allowed=False)
        dump_json(output/'run.json',record)
        try:
            model,source,rule,proof,certificate=load_model(a)
            encoded=E5Pilot10EncodedSource(a.encoded,source,view=a.view,layout=a.layout,expected_model_provenance=proof,expected_model_terminal=certificate,matching=a.matching)
            counts={s:sum(len(rows) for rows in encoded.chunks(s)) for s in SPLITS}
            if counts!=source['counts']:raise ValueError('Selected consumption incomplete')
            verify_terminal_code(record,source['evidence'],code_paths(__file__))
            source['evidence'].recheck()
            record.update(status='passed',counts=counts,model_provenance=proof,model_terminal=certificate,encoded=str(encoded.path),
                encoded_manifest_sha256=sha256(encoded.path/'run.json'),source_sha256=source['evidence'].hashes,
                limitation='All selected IDs, raw-input fingerprints, observed blocks/time, code grammar/text/histograms/SHA verified. No independent encoder/RQ numerical replay, SFT, GPS decode, full resume, or scientific quality claim.')
        except BaseException:record.update(status='failed',error=traceback.format_exc());raise
        finally:
            record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
            dump_json(output/'run.json',record)



if __name__=='__main__':main()
