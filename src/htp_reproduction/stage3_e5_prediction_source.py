"""Consume complete E5 predictions, preserving every frozen request and failure."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from transformers import GenerationConfig

from .common import ROOT,sha256
from .h1_sources import CITY_COUNTS
from .stage2_inference_core import (BATCH_SIZE,DESTINATION_SCHEMA,GENERATION_SCHEMA,InferencePopulation,
    emitted_tokens,generation_config)
from .stage2_sft_run import index_digest
from .stage3_e5_sft_source import E5SftSource,pin_owned_files
from .stage3_e5_inference_source import common_generation_cap,require_gate
from .stage3_e5_inference_run import SOURCES as INFERENCE_SOURCES,DESTINATION_POLICY
from .stage3_e5_task_corpus import pin_hashes


def validate_raw_row(row,tokenizer,manifest):
    tokens=row['generated_token_ids'];config=manifest['generation_config']
    if any(type(v) is not int or not 0<=v<len(tokenizer) for v in tokens):raise ValueError('Invalid emitted E5 token IDs')
    flags=emitted_tokens(tokens,eos_ids=config['eos_token_id'],pad_id=config['pad_token_id'],capacity=manifest['max_new_tokens'])
    if any(row[k]!=v for k,v in flags.items()):raise ValueError('E5 raw stop flags differ from emitted IDs')
    text=tokenizer.decode(tokens[:-1] if flags['stopped_on_eos'] else tokens,
        skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if row['answer_text']!=text:raise ValueError('E5 answer text differs from emitted IDs')


def validate_destination_row(row,num_roads):
    top=np.asarray(row['top_road_ids']);logs=np.asarray(row['conditional_road_log_probs']);mass=row['road_probability_mass']
    if (num_roads<5 or top.shape!=(5,) or top.dtype.kind not in 'iu' or np.any(top<0) or np.any(top>=num_roads)
            or len(np.unique(top))!=5 or logs.shape!=(5,) or not np.isfinite(logs).all()
            or np.any(logs>1e-6) or np.any(np.diff(logs)>1e-6) or np.exp(logs).sum()>1+1e-5
            or type(mass) not in [int,float] or not math.isfinite(mass) or not 0<=mass<=1+1e-5
            or type(row['unconstrained_top1_is_road']) is not bool):
        raise ValueError('Invalid full-road E5 ranking/diagnostics')


def audit_batch_journal(path,manifest,metadata):
    """metadata is only (trip ID,prefix length,generated count/EOS/cap), no labels."""
    generation=manifest['task']=='given_route';seconds=0.;prefixes=0;generated=0;eos=0;capped=0;count=0
    with Path(path).open() as f:
        for offset in range(0,len(metadata),BATCH_SIZE):
            rows=metadata[offset:offset+BATCH_SIZE];line=next(f,None)
            if line is None:raise ValueError('E5 batch journal missing final rows')
            event=json.loads(line);ids=[x['traj_id'] for x in rows];lengths=[x['prefix_tokens'] for x in rows]
            tokens=sum(x['generated_tokens'] for x in rows) if generation else None
            expected=dict(batch=offset//BATCH_SIZE+1,samples=len(rows),completed_samples=offset+len(rows),
                ids_sha256=index_digest(ids),prefix_tokens=sum(lengths),padded_input_slots=max(lengths)*len(rows),generated_tokens=tokens)
            t=event.get('inference_seconds')
            if (any(event.get(k)!=v for k,v in expected.items()) or type(t) not in [int,float] or not math.isfinite(t) or t<0):
                raise ValueError('E5 batch identity/token/padding/time journal differs')
            seconds+=t;prefixes+=sum(lengths);count+=1
            if generation:
                generated+=tokens;eos+=sum(x['stopped_on_eos'] for x in rows);capped+=sum(x['hit_generation_cap'] for x in rows)
        if next(f,None) is not None:raise ValueError('Unexpected extra E5 inference batches')
    n=len(metadata)
    if not n:raise ValueError('Complete nonempty E5 prediction population required')
    exact=dict(generated_tokens=generated if generation else None,eos_stopped_samples=eos if generation else None,
        generation_cap_samples=capped if generation else None)
    measured=dict(inference_seconds=seconds,mean_inference_seconds_per_trip=seconds/n,mean_prefix_tokens=prefixes/n)
    if generation:measured['mean_generated_tokens']=generated/n
    elif manifest.get('mean_generated_tokens') is not None:raise ValueError('Destination is next-token ranking, not sampled output')
    if any(manifest.get(k)!=v for k,v in exact.items()):raise ValueError('E5 output summary counts differ')
    for k,v in measured.items():
        x=manifest.get(k)
        if type(x) not in [int,float] or not math.isfinite(x) or not math.isclose(x,v,rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError('E5 output summary/journal measurements differ: '+k)
    return dict(batches=count,rows=n,all_ids_prefixes_stop_flags_and_journal_verified=True,
        inference_seconds=seconds,limitation='Saved prediction/text/identity/accounting checked; model logits or sampling are not independently replayed.')


class E5PredictionSource:
    def __init__(self,path,*,city,task,tokenizer_run,rule_name,rules_config,paired_protocol):
        self.path=Path(path).resolve();self.audit=None
        if not self.path.is_relative_to(ROOT/'artifacts'):raise ValueError('Owned E5 inference artifact required')
        initial=json.loads((self.path/'run.json').read_text());split=initial.get('split')
        if city not in CITY_COUNTS or split!='validation':raise ValueError('E5 formal TEST dispatch not released; complete VAL required')
        n=CITY_COUNTS[city][split]
        expected=dict(kind='stage3_e5_full_task_inference',status='completed',variant='E5',city=city,task=task,
            seed=42,completed_samples=n,requested_unique_samples=n,full_unique_coverage=True,batch_size=16,test_dispatch_allowed=False)
        if (task not in ['given_route','destination'] or any(initial.get(k)!=v for k,v in expected.items())
                or set(initial.get('source_code_sha256',{}))!=set(INFERENCE_SOURCES)):
            raise ValueError('Own completed complete-VAL E5 inference required')
        source=E5SftSource(initial['sft_run'],city=city,task=task,tokenizer_run=tokenizer_run,
            rule_name=rule_name,rules_config=rules_config,paired_protocol=paired_protocol)
        require_gate(source,initial['verification']);e=source.evidence;s=source.record
        cap,derivation=common_generation_cap(e,rules_config) if task=='given_route' else (1,None)
        identity=dict(source_sft_run_sha256=sha256(source.path/'run.json'),source_sft_git_revision=s['git_revision'],
            source_corpus=str(source.corpus.path),source_task_run_sha256=sha256(source.corpus.path/'run.json'),
            terminal_verification_sha256=sha256(initial['verification']),max_new_tokens=cap,cap_derivation=derivation,
            context_capacity=source.corpus.record['context_capacity'],tokenizer_run=str(Path(tokenizer_run).resolve()),
            paired_protocol=str(Path(paired_protocol).resolve()),rules_config=str(Path(rules_config).resolve()),
            rule_name=s['rule_name'],rule=s['rule'],model_provenance=s['model_provenance'])
        if any(initial.get(k)!=v for k,v in identity.items()):raise ValueError('E5 prediction source/config identity differs')
        if any(initial['source_sha256'].get(k)!=h for k,h in e.hashes.items()):raise ValueError('E5 prediction source chain differs')
        pin_hashes(e,initial['source_sha256']);pin_hashes(e,initial['source_code_sha256'],root=ROOT)
        self.record=e.record(self.path/'run.json');r=self.record
        if r!=initial:raise ValueError('E5 inference manifest changed during authentication')
        base_config=GenerationConfig.from_pretrained(s['base_model'],local_files_only=True)
        if base_config.to_dict()!=r['inherited_base_generation_config']:raise ValueError('E5 inherited generation config differs')
        if task=='given_route':
            config=generation_config(SimpleNamespace(generation_config=base_config),source.tokenizer,cap).to_dict()
            if r.get('generation_config')!=config:raise ValueError('E5 sampling/cap/EOS configuration differs')
        elif r.get('classification_policy')!=DESTINATION_POLICY:raise ValueError('E5 destination ranking policy differs')
        if len(r['shards'])!=math.ceil(n/1024):raise ValueError('Incomplete E5 prediction shard schedule')
        names={'batches.jsonl'}
        for i,shard in enumerate(r['shards']):
            name=f'predictions/chunk_{i:06d}.parquet';names.add(name)
            if (Path(shard['path']).resolve()!=self.path/name or shard['rows']!=min(1024,n-i*1024)
                    or r['output_sha256'].get(name)!=shard['sha256']):raise ValueError('E5 prediction shard identity differs')
        if set(r['output_sha256'])!=names:raise ValueError('Unexpected E5 inference outputs')
        pin_owned_files(e,self.path,{**r['output_sha256'],'run.json':e.hashes[str(self.path/'run.json')]})
        self.source=source;self.evidence=e;self.tokenizer=source.tokenizer
        self.population=InferencePopulation(source.corpus,split);e.recheck()

    def chunks(self):
        r=self.record;task=r['task'];schema=GENERATION_SCHEMA if task=='given_route' else DESTINATION_SCHEMA
        expected=(row for batch in self.population.batches() for row in batch);metadata=[]
        for shard in r['shards']:
            self.evidence.check(shard['path'],shard['sha256']);table=pq.read_table(shard['path'])
            if table.num_rows!=shard['rows'] or not table.schema.equals(schema,check_metadata=False):
                raise ValueError('E5 prediction schema/count differs')
            rows=table.to_pylist()
            for row in rows:
                original=next(expected,None)
                if original is None or any(row[k]!=original[k] for k in ['traj_id','prefix_tokens','match_status']):
                    raise ValueError('E5 prediction identity/prefix/failure differs from complete task population')
                meta={k:row[k] for k in ['traj_id','prefix_tokens']}
                if task=='given_route':
                    if row['given_route']!=original['given_route']:raise ValueError('E5 public route differs')
                    validate_raw_row(row,self.tokenizer,r)
                    meta.update({k:row[k] for k in ['generated_tokens','stopped_on_eos','hit_generation_cap']})
                else:validate_destination_row(row,self.source.source['cfg']['num_roads'])
                metadata.append(meta)
            yield rows
        if next(expected,None) is not None or len(metadata)!=len(self.population):raise ValueError('Incomplete E5 frozen requests')
        self.audit=audit_batch_journal(self.path/'batches.jsonl',r,metadata)
        self.evidence.recheck()
