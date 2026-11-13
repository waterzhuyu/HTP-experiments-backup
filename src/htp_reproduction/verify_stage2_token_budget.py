"""Terminal full TRAIN cost audit verification, no raw-data/model re-execution."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np
from transformers import AutoTokenizer

from .common import ROOT,dump_json,revision,sha256
from .h1_sources import verified_rq_source
from .stage2_text import legacy_answer,shared_special_tokens


VARIANTS=('E3-a','E3-b','E3-c')


def verify_arrays(arrays,expected_ids,*,legacy_unit_tokens,legacy_overhead):
    n=len(expected_ids);names=['traj_ids','native_points','roads','prefix_tokens']
    names += [v+'_'+k for v in VARIANTS for k in ['target_tokens','context_tokens','rq_tuples','empty_roads']]
    if set(arrays)!=set(names):raise ValueError('Missing or unexpected cost columns')
    for name in names:
        a=arrays[name]
        if a.shape!=(n,) or a.dtype.kind not in 'iu' or np.any(a<0):raise ValueError('Invalid cost column: '+name)
    if not np.array_equal(np.sort(arrays['traj_ids']),expected_ids):raise ValueError('Not complete unique frozen TRAIN')
    if any(np.any(arrays[k]<1) for k in ['native_points','roads','prefix_tokens']):raise ValueError('Empty native sample')
    a=arrays['E3-a_rq_tuples']
    if not np.array_equal(a,(arrays['native_points']+7)//8) or np.any(arrays['E3-a_empty_roads']):
        raise ValueError('Legacy tuple support differs')
    if not np.array_equal(arrays['E3-a_target_tokens'],a*legacy_unit_tokens+legacy_overhead):
        raise ValueError('Legacy actual target length differs from atomic serialization')
    for v in VARIANTS:
        if not np.array_equal(arrays[v+'_context_tokens'],arrays['prefix_tokens']+arrays[v+'_target_tokens']):
            raise ValueError('Prompt/target/context counts do not add up')
    for v in ['E3-b','E3-c']:
        expected=3+2*arrays['roads']+arrays[v+'_empty_roads']+5*arrays[v+'_rq_tuples']
        if not np.array_equal(arrays[v+'_target_tokens'],expected):raise ValueError('Interleaved actual target length differs')
    if (not np.array_equal(arrays['E3-b_empty_roads'],arrays['E3-c_empty_roads'])
            or not np.array_equal(arrays['E3-c_rq_tuples'],arrays['roads']-arrays['E3-c_empty_roads'])
            or np.any(arrays['E3-b_rq_tuples']<arrays['E3-c_rq_tuples']) or np.any(arrays['E3-c_rq_tuples']<1)):
        raise ValueError('Road occurrence/nonempty block accounting differs')
    return dict(full_unique_train_rows=n,all_columns_checked=len(names),all_row_equations_passed=True)


def check_statistics(values,report):
    if (float(values.mean())!=report['mean'] or int(values.min())!=report['min'] or int(values.max())!=report['max']
            or any(float(np.quantile(values,float(q)))!=value for q,value in report['quantiles'].items())):
        raise ValueError('Reported cost statistics differ from full arrays')


def verify(path):
    path=Path(path).resolve();r=json.loads((path/'run.json').read_text())
    if (r.get('kind')!='stage2_full_train_text_budget_audit' or r.get('status')!='completed' or r.get('seed')!=42
            or not r.get('full_train_only') or r.get('formal_hypothesis_result') is not False
            or r.get('actual_budget_matched') is not False):
        raise ValueError('Completed full TRAIN engineering cost audit required')
    digest=sha256(path/'run.json');source=verified_rq_source(ROOT/f'artifacts/corpus/htp_{r["city"]}_full_corpus_seed42')
    e=source['evidence'];baseline_hashes=e.hashes.copy()
    if r['samples']!=source['counts']['train'] or r['full_unique_coverage']!=source['counts']['train']:
        raise ValueError('Audit is not the full TRAIN population')
    if any(r['source_sha256'].get(k)!=v for k,v in baseline_hashes.items()):raise ValueError('Audit source chain differs')
    for name,expected in r['source_sha256'].items():e.check(name,expected)
    for name,expected in r['source_code_sha256'].items():e.check(ROOT/name,expected)
    for name,expected in r['base_tokenizer_files_sha256'].items():e.check(Path(r['base_model'])/name,expected)
    for name,expected in r['output_sha256'].items():e.check(path/name,expected)
    # The producer authenticated native layout once at startup; terminal checking
    # independently verifies every native-cache output against its original run.
    cache=ROOT/f'artifacts/stage2_native/{r["city"]}_20261114_attempt1';c=e.record(cache/'run.json')
    if c['status']!='completed':raise ValueError('Native layout cache changed')
    for name,expected in c['output_sha256'].items():e.check(cache/name,expected)
    tokenizer=AutoTokenizer.from_pretrained(path/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocabulary=json.loads((path/'shared_vocabulary.json').read_text());tokens=shared_special_tokens(r['num_roads'])
    if (vocabulary['added_tokens']!=tokens or tokenizer.convert_tokens_to_ids(tokens)!=vocabulary['added_ids']
            or len(tokenizer)!=vocabulary['vocabulary_size']):raise ValueError('Persisted common vocabulary differs')
    encoded=tokenizer(tokens,padding=False,truncation=False,add_special_tokens=False)['input_ids']
    pairs=tokenizer([t+t for t in tokens],padding=False,truncation=False,add_special_tokens=False)['input_ids']
    if encoded!=[[i] for i in vocabulary['added_ids']] or pairs!=[[i,i] for i in vocabulary['added_ids']]:
        raise ValueError('Persisted vocabulary is not atomic')
    lengths=[len(tokenizer.encode(legacy_answer(np.zeros((n,4),dtype=np.int64),[0,0,0])+'<|im_end|>',add_special_tokens=False)) for n in [1,2]]
    unit=lengths[1]-lengths[0];overhead=lengths[0]-unit
    with np.load(path/'lengths.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    result=verify_arrays(arrays,source['ids']['train'],legacy_unit_tokens=unit,legacy_overhead=overhead)
    check_statistics(arrays['prefix_tokens'],r['common_input_tokens']);check_statistics(arrays['native_points'],r['native_points'])
    for v in VARIANTS:
        m=r['variants'][v];target=arrays[v+'_target_tokens'];context=arrays[v+'_context_tokens']
        for column,key in [('target_tokens','target_tokens'),('context_tokens','context_tokens'),('rq_tuples','rq_tuples'),('empty_roads','empty_road_markers')]:
            check_statistics(arrays[v+'_'+column],m[key])
        if (float(target.sum()/arrays['E3-a_target_tokens'].sum())!=m['target_ratio_to_e3a']
                or float(context.sum()/arrays['E3-a_context_tokens'].sum())!=m['context_ratio_to_e3a']
                or int(np.sum(context>r['model_context_capacity']))!=m['above_base_context_capacity']
                or float((target*arrays['prefix_tokens']+target*(target+1)//2).mean())!=m['decode_attention_pairs_mean']):
            raise ValueError('Budget aggregate ratios/capacity/attention diagnostic differ')
    e.recheck()
    if sha256(path/'run.json')!=digest:raise ValueError('Completed audit manifest changed during verification')
    return dict(**result,city=r['city'],source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=digest,verified_artifact_sha256=e.hashes,legacy_unit_tokens=unit,legacy_overhead=overhead,
        shared_vocabulary_atomic=True,variants=r['variants'],gpu_hours=0,formal_hypothesis_result=False,
        limitation='Full artifact/count verification only; no real b/c codes, new LLM inference, matched compute budget or H2 quality result.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    git=revision();start=time.monotonic()
    if args.output.exists():raise FileExistsError(args.output)
    record=dict(kind='stage2_token_budget_terminal_verification',status='running',git_revision=git,
        audit=str(args.audit.resolve()),started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(args.output,record)
    try:record.update(verify(args.audit),status='passed')
    except BaseException as error:
        record.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        record.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat());dump_json(args.output,record)


if __name__=='__main__':main()
