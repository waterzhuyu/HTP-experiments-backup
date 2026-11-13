"""Verify complete task artifacts and actual text boundaries, without LLM execution."""
import argparse
from datetime import datetime,timezone
from itertools import chain,islice
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from .common import ROOT,dump_json,revision,sha256
from .h1_sources import SPLITS,verified_rq_source
from .stage2_destination_labels import load_destination_targets
from .stage2_encoded_source import EncodedSource
from .stage2_task_corpus import given_route_rows,destination_rows,tokenize_rows
from .stage2_task_source import TaskCorpus,compare_train_cost
from .stage2_text import shared_special_tokens
from .verify_stage2_token_budget import check_statistics


def verify(args,r):
    path=args.corpus.resolve();manifest=json.loads((path/'run.json').read_text())
    source=verified_rq_source(ROOT/f'artifacts/corpus/htp_{manifest["city"]}_full_corpus_seed42')
    corpus=TaskCorpus(path,source,variant=manifest['variant'],task=manifest['task']);e=source['evidence']
    tokenizer=AutoTokenizer.from_pretrained(path/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocab=json.loads((path/'shared_vocabulary.json').read_text());tokens=shared_special_tokens(manifest['num_roads'])
    if (vocab['added_tokens']!=tokens or vocab['added_ids']!=tokenizer.convert_tokens_to_ids(tokens)
            or len(tokenizer)!=vocab['vocabulary_size'] or vocab['vocabulary_size']!=manifest['vocabulary']['vocabulary_size']):
        raise ValueError('Saved task vocabulary differs')
    export=None
    if manifest['task']=='destination' or manifest['variant']!='E3-a':
        # EncodedSource compares only original baseline evidence before loading.
        export_source=verified_rq_source(source['corpus'])
        export=EncodedSource(manifest['encoded_artifact'],export_source,variant=manifest['variant'],view=manifest['view'])
    budget=None
    if args.budget_verification:
        b=e.record(args.budget_verification)
        if b.get('status')!='passed' or b.get('kind')!='stage2_token_budget_terminal_verification' or b.get('city')!=source['city']:
            raise ValueError('Passed same-city terminal cost verification required')
        audit=Path(b['audit']);a=e.record(audit/'run.json')
        if sha256(audit/'run.json')!=b['source_run_sha256']:raise ValueError('Cost audit changed after verification')
        for name,digest in b['verified_artifact_sha256'].items():e.check(name,digest)
        if a['samples']!=source['counts']['train'] or manifest['task']!='given_route':raise ValueError('Cost task/population differs')
        with np.load(audit/'lengths.npz',allow_pickle=False) as z:budget={k:z[k] for k in z.files}
    r.update(source_experiment_id=manifest['experiment_id'],source_git_revision=manifest['git_revision'],
        city=source['city'],variant=manifest['variant'],task=manifest['task'],splits={},full_unique_coverage=0)
    for split in SPLITS:
        if manifest['task']=='given_route':
            original=source['corpus']/f'llm_{split}_traj.parquet';e.check(original,source['cr']['splits'][split]['parquet_sha256'])
            frame=pd.read_parquet(original,columns=['traj_id','desc','answer'])
            if not np.array_equal(frame.traj_id.to_numpy(),source['ids'][split]):raise ValueError('Original corpus order changed')
        else:
            label_root=ROOT/f'artifacts/stage2_destination/stage2_{source["city"]}_full_destination_labels_seed42_attempt1'
            targets,_,labels=load_destination_targets(label_root,split,corpus_path=source['corpus'])
            e.check(label_root/'run.json')
            for name,digest in labels['output_sha256'].items():e.check(label_root/name,digest)
        encoded=chain.from_iterable(export.chunks(split)) if export else None
        ids=[];lengths=dict(prefix=[],target=[],context=[]);statuses={}
        for chunk in corpus.chunks(split):
            actual=list(islice(encoded,len(chunk))) if encoded is not None else None
            if manifest['task']=='given_route':
                indices=np.searchsorted(source['ids'][split],[row['traj_id'] for row in chunk]);part=frame.iloc[indices]
                expected=given_route_rows(part.traj_id.tolist(),part.desc.tolist(),part.answer.tolist(),
                    variant=manifest['variant'],num_roads=manifest['num_roads'],encoded=actual)
            else:expected=destination_rows(actual,targets,variant=manifest['variant'],num_roads=manifest['num_roads'])
            expected=tokenize_rows(tokenizer,expected,max_context=manifest['context_capacity'])
            if chunk!=expected:raise ValueError('Saved text/token/answer boundary differs from authenticated task source')
            for row in chunk:
                ids.append(row['traj_id']);lengths['prefix'].append(row['prefix_tokens']);lengths['target'].append(row['target_tokens'])
                lengths['context'].append(len(row['input_ids']));s=row['match_status'];statuses[s]=statuses.get(s,0)+1
            if len(ids)%16384==0:print(json.dumps(dict(split=split,verified_rows=len(ids))),flush=True)
        if encoded is not None and next(encoded,None) is not None:raise ValueError('Unconsumed real-code rows')
        m=manifest['splits'][split]
        for key,values in lengths.items():check_statistics(np.asarray(values,dtype=np.int64),m['token_lengths'][key])
        if statuses!=m['status_counts']:raise ValueError('Match status counts differ')
        summary=dict(rows=len(ids),complete_unique_ids=True,all_text_and_token_boundaries_verified=True,
            token_lengths=m['token_lengths'],status_counts=statuses)
        if split=='train' and budget is not None:summary['cost_audit_crosscheck']=compare_train_cost(ids,lengths['prefix'],lengths['target'],budget,manifest['variant'])
        r['splits'][split]=summary;r['full_unique_coverage']+=len(ids);dump_json(args.output,r)
    if export:export.evidence.recheck();e.hashes.update(export.evidence.hashes)
    e.recheck();r.update(verified_artifact_sha256=e.hashes,source_run_sha256=sha256(path/'run.json'),
        formal_hypothesis_result=False,actual_budget_matched=False,gpu_hours=0,
        limitation='Complete data/source/token-boundary validation only; no LLM training, generation, GPS decoding or H2 quality result.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--budget-verification',type=Path)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();git=revision();start=time.monotonic()
    if args.output.exists():raise FileExistsError(args.output)
    r=dict(kind='stage2_task_corpus_terminal_verification',status='running',git_revision=git,
        started_utc=datetime.now(timezone.utc).isoformat(),corpus=str(args.corpus.resolve()),
        command=['uv','run','--frozen','python','-m','htp_reproduction.verify_stage2_task_corpus',*sys.argv[1:]],
        source_code_sha256={str(Path('src/htp_reproduction')/n):sha256(ROOT/'src/htp_reproduction'/n)
            for n in ['stage2_task_source.py','verify_stage2_task_corpus.py']})
    dump_json(args.output,r)
    try:
        verify(args,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Verifier code changed')
        r['status']='passed'
    except BaseException as error:r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output,r)


if __name__=='__main__':main()
