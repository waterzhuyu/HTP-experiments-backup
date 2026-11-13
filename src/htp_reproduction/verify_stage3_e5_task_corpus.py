"""CPU full-row E5 task corpus verification before SFT; no model execution."""
import argparse
from datetime import datetime, timezone
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import SPLITS
from .stage2_task_corpus import tokenize_rows, summarize_lengths
from .stage2_text import build_shared_tokenizer
from .stage3_e5_task_corpus import SOURCES as TASK_SOURCES, load_export, task_chunks
from .stage3_e5_task_source import E5TaskCorpus

SOURCES=sorted(set(TASK_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'verify_stage3_e5_task_corpus','stage3_e5_task_source','stage2_task_source']]))


def verify(args,record):
    path=args.corpus.resolve();manifest=json.loads((path/'run.json').read_text())
    # User-supplied expected rule/model/protocol remain mandatory, not taken
    # from the corpus being verified. City/task/export location are discovered.
    args.city=manifest['city'];args.task=manifest['task'];args.encoded=Path(manifest['encoded_artifact'])
    source,export,rule,provenance=load_export(args);e=source['evidence']
    corpus=E5TaskCorpus(path,source,task=args.task,expected_rule=rule,expected_model_provenance=provenance)
    if corpus.record!=manifest or manifest.get('rule_name')!=args.rule:
        raise ValueError('Task manifest changed or explicit working point differs')
    fresh,vocabulary=build_shared_tokenizer(manifest['tokenizer_base'],manifest['num_roads'])
    saved=AutoTokenizer.from_pretrained(path/'tokenizer',local_files_only=True,trust_remote_code=False)
    stored=json.loads((path/'shared_vocabulary.json').read_text())
    if (stored!=vocabulary or saved.get_vocab()!=fresh.get_vocab()
            or saved.special_tokens_map!=fresh.special_tokens_map
            or json.loads(saved.backend_tokenizer.to_str())!=json.loads(fresh.backend_tokenizer.to_str())
            or manifest['vocabulary']!={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}}):
        raise ValueError('Saved tokenizer or exact shared vocabulary differs from original base')
    base=Path(manifest['tokenizer_base'])
    for p in base.iterdir():
        if p.suffix in {'.json','.txt','.model'}:
            digest=sha256(p)
            if manifest['source_sha256'].get(str(p.resolve()))!=digest:
                raise ValueError('Tokenizer base source differs')
            e.check(p,digest)
    if manifest['context_capacity']!=json.loads((base/'config.json').read_text())['max_position_embeddings']:
        raise ValueError('Original Qwen context capacity differs')
    labels=Path(manifest['labels_artifact']) if manifest.get('labels_artifact') else None
    if (args.task=='destination')!=(labels is not None):raise ValueError('Correct independent labels artifact required')
    record.update(source_experiment_id=manifest['experiment_id'],source_git_revision=manifest['git_revision'],
        city=source['city'],task=args.task,variant='E5',rule=manifest['rule'],
        model_provenance=provenance,splits={},full_unique_coverage=0)
    sentinel=object()
    for split in SPLITS:
        actual=corpus.chunks(split)
        rebuilt=task_chunks(export,source,split,task=args.task,labels_path=labels)
        lengths=dict(prefix=[],target=[],context=[]);statuses={};ids=[]
        for rows,expected in zip_longest(actual,rebuilt,fillvalue=sentinel):
            if rows is sentinel or expected is sentinel:raise ValueError('Task/export shard population differs')
            tokenized=tokenize_rows(fresh,expected,max_context=manifest['context_capacity'])
            if rows!=tokenized:
                raise ValueError('Saved E5 text/tokens/answer boundary differs from independently rebuilt task')
            for row in rows:
                ids.append(row['traj_id']);lengths['prefix'].append(row['prefix_tokens'])
                lengths['target'].append(row['target_tokens']);lengths['context'].append(len(row['input_ids']))
                status=row['match_status'];statuses[status]=statuses.get(status,0)+1
            if len(ids)%16384==0:print(json.dumps(dict(split=split,verified_rows=len(ids))),flush=True)
        if not np.array_equal(np.sort(ids),source['ids'][split]):
            raise ValueError('Incomplete independent E5 task ID coverage')
        if statuses!=manifest['splits'][split]['status_counts']:
            raise ValueError('Saved task status denominator differs')
        statistics={k:summarize_lengths(v) for k,v in lengths.items()}
        if statistics!=manifest['splits'][split]['token_lengths']:
            raise ValueError('Saved E5 length statistics differ')
        record['splits'][split]=dict(rows=len(ids),full_unique_coverage=True,
            all_text_and_tokens_rebuilt=True,all_answer_boundaries_verified=True,
            status_counts=statuses,token_lengths=statistics)
        record['full_unique_coverage']+=len(ids);dump_json(args.output,record)
    e.recheck()
    record.update(source_run_sha256=sha256(path/'run.json'),verified_artifact_sha256=e.hashes,
        formal_hypothesis_result=False,actual_budget_matched=False,scientific_gate_verified=False,
        limitation='Complete source/text/token/boundary/denominator reconstruction only; consumes authenticated real RQ codes without recomputing encoder or GPS matching. No fitting, LLM generation, GPS quality or E5 decision.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--paired-protocol',type=Path,required=True)
    p.add_argument('--rule',choices=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s'],required=True)
    p.add_argument('--rules-config',type=Path,default=ROOT/'configs/stage3_e5_rules.json')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU verification requires explicit empty CUDA_VISIBLE_DEVICES')
    args.output=args.output.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'):p.error('Verification output must remain in authoritative artifacts')
    git=revision();start=time.monotonic();torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:f.write('{}\n')
    record=dict(kind='stage3_e5_task_corpus_terminal_verification',status='running',git_revision=git,
        corpus=str(args.corpus.resolve()),seed=42,device='cpu',gpu_hours=0,
        started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})
    dump_json(args.output,record)
    try:
        verify(args,record)
        for name,digest in record['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Task verifier implementation changed')
        record['status']='passed'
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start)
        dump_json(args.output,record)


if __name__=='__main__':main()
