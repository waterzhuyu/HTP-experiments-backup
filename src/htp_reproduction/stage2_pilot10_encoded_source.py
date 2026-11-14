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
from .stage2_pilot10_encode_run import SOURCES
from .stage2_pilot10_encoding import input_batches, input_contract, validate_row
from .stage2_pilot10_model_source import owned, load_terminal_pilot10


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


class Pilot10EncodedSource:
    def __init__(self,path,source,*,view,variant,expected_model_provenance,matching=None):
        self.path=owned(path);self.source=source;self.view=view;self.variant=variant
        self.matching=None if matching is None else owned(matching)
        self.evidence=source['evidence'];original=self.evidence.hashes.copy()
        self.record=self.evidence.record(self.path/'run.json');r=self.record
        if (view not in {'full_native','prefix80'} or variant not in {'E3-a','E3-b','E3-c'}
                or (view=='prefix80')!=(matching is not None)):
            raise ValueError('Explicit pilot variant/view/matching required')
        required=dict(kind='stage2_pilot10_encoded_corpus',status='completed',city=source['city'],
            view=view,variant=variant,seed=42,population_policy=POLICY,data_fraction=.1,
            counts=source['counts'],num_roads=source['cfg']['num_roads'],device='cpu',cpu_threads=1,
            encoder_batch_size=1,full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
            population_manifest=str(source['population_manifest']),
            matching_path=None if self.matching is None else str(self.matching),
            selected_unique_coverage=sum(source['counts'].values()))
        if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in required.items()):
            raise ValueError('Exact complete selected10% encoding contract required')
        if (r.get('experiment_id')!=self.path.name or r.get('resolved_model_config')!=source['cfg']
                or set(r.get('splits',{}))!=set(SPLITS)):
            raise ValueError('Pilot run path/model config/TRAIN-VAL layout differs')
        proof=r.get('model_provenance',{})
        if (proof!=expected_model_provenance or proof.get('kind')!='authenticated_pilot10_tokenizer'
                or proof.get('city')!=source['city'] or proof.get('variant')!=variant):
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
                validate_row(row,view=self.view,variant=self.variant,num_roads=self.source['cfg']['num_roads'])
                contract=input_contract(item,view=self.view,variant=self.variant,num_roads=self.source['cfg']['num_roads'])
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
    p.add_argument('--variant',required=True,choices=['E3-a','E3-b','E3-c'])
    p.add_argument('--view',required=True,choices=['full_native','prefix80'])
    for name in ['tokenizer','manifest','encoded','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--matching',type=Path);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Explicit empty CUDA_VISIBLE_DEVICES required')
    if (a.view=='prefix80')!=(a.matching is not None):p.error('Matching required exactly for prefix80')
    torch.set_num_threads(1);git=revision();started=time.monotonic();output=owned(a.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as handle:handle.write('{}\n')
    record=dict(kind='stage2_pilot10_encoding_terminal_verification',status='running',city=a.city,
        variant=a.variant,view=a.view,git_revision=git,seed=42,device='cpu',cpu_threads=1,
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in [*SOURCES,'src/htp_reproduction/stage2_pilot10_encoded_source.py']},
        started_utc=datetime.now(timezone.utc).isoformat(),formal_hypothesis_result=False,
        full_dispatch_allowed=False,test_dispatch_allowed=False)
    dump_json(output,record)
    try:
        model,source,proof=load_terminal_pilot10(a.tokenizer,city=a.city,variant=a.variant,manifest_path=a.manifest)
        encoded=Pilot10EncodedSource(a.encoded,source,view=a.view,variant=a.variant,expected_model_provenance=proof,matching=a.matching)
        counts={s:sum(len(rows) for rows in encoded.chunks(s)) for s in SPLITS}
        if counts!=source['counts']:raise ValueError('Selected consumption incomplete')
        record.update(status='passed',counts=counts,model_provenance=proof,encoded=str(encoded.path),
            encoded_manifest_sha256=sha256(encoded.path/'run.json'),source_sha256=source['evidence'].hashes,
            limitation='All selected IDs, raw-input fingerprints, observed blocks/time, code grammar/text/histograms/SHA verified. No independent encoder/RQ numerical replay, SFT, GPS decode, full resume, or scientific quality claim.')
    except BaseException:record.update(status='failed',error=traceback.format_exc());raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(output,record)


if __name__=='__main__':main()
