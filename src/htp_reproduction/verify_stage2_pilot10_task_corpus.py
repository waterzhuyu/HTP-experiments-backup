"""Independent all-selected-row task text/token reconstruction from own codes."""
from datetime import datetime, timezone
from itertools import zip_longest
import json
import sys
import time
import traceback

import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import (SOURCES as TASK_SOURCES, arguments, load_export, task_chunks, pin)
from .stage2_pilot10_task_source import Pilot10TaskCorpus
from .stage2_task_corpus import tokenize_rows
from .stage2_text import build_shared_tokenizer

SOURCES=sorted(set(TASK_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_pilot10_task_source','verify_stage2_pilot10_task_corpus']]))


def verify(a,record):
    source,export,proof=load_export(a);e=source['evidence']
    corpus=Pilot10TaskCorpus(a.corpus,source,task=a.task,variant=a.variant,expected_model_provenance=proof,
        encoded=a.encoded,tokenizer=a.tokenizer,model=a.model,matching=a.matching,labels=a.labels)
    r=corpus.record;fresh,vocabulary=build_shared_tokenizer(a.model,source['cfg']['num_roads'])
    saved=AutoTokenizer.from_pretrained(corpus.path/'tokenizer',local_files_only=True,trust_remote_code=False)
    stored=json.loads((corpus.path/'shared_vocabulary.json').read_text())
    if (stored!=vocabulary or saved.get_vocab()!=fresh.get_vocab() or saved.special_tokens_map!=fresh.special_tokens_map
            or json.loads(saved.backend_tokenizer.to_str())!=json.loads(fresh.backend_tokenizer.to_str())
            or r['vocabulary']!={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}}):
        raise ValueError('Saved tokenizer semantics differ from fresh base')
    for p in a.model.resolve().iterdir():
        if p.suffix in {'.json','.txt','.model'}:
            if r['source_sha256'].get(str(p))!=sha256(p):raise ValueError('Base tokenizer source differs')
            e.check(p)
    if r['context_capacity']!=json.loads((a.model/'config.json').read_text())['max_position_embeddings']:
        raise ValueError('Base context capacity differs')
    record.update(source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        model_provenance=proof,counts=source['counts'],splits={},selected_unique_coverage=0)
    sentinel=object()
    for split in SPLITS:
        actual=corpus.chunks(split)
        rebuilt=task_chunks(export,source,split,task=a.task,variant=a.variant,labels_path=a.labels)
        ids=[]
        for rows,wanted in zip_longest(actual,rebuilt,fillvalue=sentinel):
            if rows is sentinel or wanted is sentinel:raise ValueError('Task and export population differ')
            if rows!=tokenize_rows(fresh,wanted,max_context=r['context_capacity']):
                raise ValueError('Saved text/tokens/answer boundary differ from independent reconstruction')
            ids.extend(x['traj_id'] for x in rows)
        if ids!=source['ids'][split].tolist():raise ValueError('Incomplete independent canonical IDs')
        record['splits'][split]=dict(rows=len(ids),selected_unique_coverage=True,all_text_and_tokens_rebuilt=True,
            all_answer_boundaries_verified=True,status_counts=r['splits'][split]['status_counts'],token_lengths=r['splits'][split]['token_lengths'])
        record['selected_unique_coverage']+=len(ids)
    # Fresh reads may never silently replace the producer's source digest.
    pin(e,r['source_sha256']);e.recheck()
    record.update(source_run_sha256=sha256(corpus.path/'run.json'),verified_artifact_sha256=e.hashes,
        actual_budget_matched=False,formal_hypothesis_result=False,
        limitation='All selected TRAIN/VAL text, tokens, canonical IDs, boundaries, failures and SHA rebuilt. No encoder/RQ numeric replay, FMM rerun, production SFT, LLM generation, GPS quality or formal conclusion.')


def main():
    a=arguments(terminal=True);torch.set_num_threads(1);git=revision();started=time.monotonic();output=owned(a.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as handle:handle.write('{}\n')
    record=dict(kind='stage2_pilot10_task_terminal_verification',status='running',city=a.city,variant=a.variant,
        task=a.task,population_policy=POLICY,data_fraction=.1,seed=42,device='cpu',cpu_threads=1,
        git_revision=git,corpus=str(owned(a.corpus)),full_dispatch_allowed=False,test_dispatch_allowed=False,
        formal_hypothesis_result=False,started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES})
    dump_json(output,record)
    try:
        verify(a,record)
        for name,digest in record['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Verifier source changed')
        record['status']='passed'
    except BaseException:record.update(status='failed',error=traceback.format_exc());raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        dump_json(output,record)


if __name__=='__main__':main()
