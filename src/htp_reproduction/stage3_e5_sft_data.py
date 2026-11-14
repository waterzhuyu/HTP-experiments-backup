"""E5 SFT data authentication, canonical ID indexing and real TRAIN cost checks."""
from collections import OrderedDict
from numbers import Integral
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, sha256
from .h1_sources import SPLITS
from .stage2_sft_data import VerifiedTaskDataset
from .stage2_sft_run import index_digest
from .stage3_e5_task_corpus import pin_hashes
from .verify_stage3_e5_task_corpus import SOURCES as TERMINAL_SOURCES
from .verify_stage3_e5_cost import validate_arrays, VARIANTS


def require_terminal_verification(corpus,path):
    path=Path(path).resolve();e=corpus.evidence;r=corpus.record
    baseline=e.hashes.copy();v=e.record(path)
    if (v.get('kind')!='stage3_e5_task_corpus_terminal_verification' or v.get('status')!='passed' or v.get('seed')!=42
            or v.get('source_experiment_id')!=r['experiment_id'] or v.get('source_git_revision')!=r['git_revision']
            or v.get('source_run_sha256')!=sha256(corpus.path/'run.json')
            or any(v.get(k)!=r[k] for k in ['city','variant','task','rule','model_provenance','full_unique_coverage'])
            or set(v.get('splits',{}))!=set(SPLITS)
            or set(v.get('source_code_sha256',{}))!=set(TERMINAL_SOURCES)):
        raise ValueError('Passed complete verification of this exact E5 task/model/rule required')
    for split in SPLITS:
        s=v['splits'][split];m=r['splits'][split]
        if (s.get('rows')!=r['counts'][split] or s.get('full_unique_coverage') is not True
                or s.get('all_text_and_tokens_rebuilt') is not True or s.get('all_answer_boundaries_verified') is not True
                or s.get('status_counts')!=m['status_counts'] or s.get('token_lengths')!=m['token_lengths']):
            raise ValueError('E5 terminal lacks complete split/text/denominator evidence')
    baseline.pop(str(path),None)
    if any(v['verified_artifact_sha256'].get(k)!=digest for k,digest in baseline.items()):
        raise ValueError('E5 verified task source/output fingerprints differ')
    pin_hashes(e,v['verified_artifact_sha256'])
    pin_hashes(e,v['source_code_sha256'],root=ROOT)
    return v


class VerifiedE5TaskDataset(VerifiedTaskDataset):
    """Canonical sorted traj_id index; token columns remain compact Arrow shards."""

    def __init__(self,corpus,split,verification,*,cache_shards=None):
        if split not in SPLITS or (cache_shards is not None and (type(cache_shards) is not int or cache_shards<1)):
            raise ValueError('Known split and positive bounded cache required')
        require_terminal_verification(corpus,verification)
        self.corpus=corpus;self.split=split;self.cache=OrderedDict()
        self.shards=corpus.record['splits'][split]['shards']
        self.ends=np.cumsum([s['rows'] for s in self.shards]).tolist()
        self.cache_shards=len(self.shards) if cache_shards is None else cache_shards
        if not self.ends or self.ends[-1]!=corpus.record['counts'][split]:
            raise ValueError('Incomplete E5 dataset index')
        ids=[];prefix=[];target=[]
        for shard in self.shards:
            corpus.evidence.check(shard['path'],shard['sha256'])
            table=pq.read_table(shard['path'],columns=['traj_id','prefix_tokens','target_tokens'])
            if table.num_rows!=shard['rows']:raise ValueError('E5 length/index row count changed')
            ids.extend(table['traj_id'].to_pylist())
            prefix.extend(table['prefix_tokens'].to_pylist());target.extend(table['target_tokens'].to_pylist())
        self.physical_ids=np.asarray(ids,dtype=np.int64)
        expected=np.asarray(corpus.source['ids'][split])
        if (len(ids)!=len(expected) or len(set(ids))!=len(ids)
                or not np.array_equal(np.sort(self.physical_ids),expected)):
            raise ValueError('Canonical frozen E5 ID population differs')
        self.canonical_to_physical=np.argsort(self.physical_ids,kind='stable')
        self.canonical_ids=self.physical_ids[self.canonical_to_physical]
        self.prefix_tokens=np.asarray(prefix,dtype=np.int64)[self.canonical_to_physical]
        self.target_tokens=np.asarray(target,dtype=np.int64)[self.canonical_to_physical]
        if np.any(self.prefix_tokens<1) or np.any(self.target_tokens<1):raise ValueError('Positive exact token lengths required')
        self.order_evidence=dict(policy='Sorted frozen traj_id before seed42 epoch permutation',
            rows=len(self),canonical_traj_ids_sha256=index_digest(self.canonical_ids),
            physical_traj_ids_sha256=index_digest(self.physical_ids),
            canonical_to_physical_sha256=index_digest(self.canonical_to_physical),
            prefix_tokens_sha256=index_digest(self.prefix_tokens),target_tokens_sha256=index_digest(self.target_tokens))

    def _row(self,index):
        if not isinstance(index,Integral) or isinstance(index,bool) or not 0<=index<len(self):raise IndexError(index)
        row=super()._row(int(self.canonical_to_physical[int(index)]))
        if (row['traj_id']!=int(self.canonical_ids[index])
                or row['prefix_tokens']!=int(self.prefix_tokens[index])
                or row['target_tokens']!=int(self.target_tokens[index])):
            raise ValueError('Stored row differs from canonical E5 index/length')
        return row


def engineering_groups(dataset):
    if len(dataset)<64:raise ValueError('Complete real TRAIN with at least64 trips required')
    ids=np.arange(len(dataset))
    return [np.lexsort((ids,-(dataset.prefix_tokens+dataset.target_tokens)))[:64].tolist(),
            np.lexsort((ids,-dataset.target_tokens))[:64].tolist()]


def compare_train_cost(ids,targets,arrays,rule_name):
    ids=np.asarray(ids);targets=np.asarray(targets);original=arrays['traj_ids'];order=np.argsort(original)
    if (rule_name not in VARIANTS or rule_name=='fixed8_road' or ids.ndim!=1
            or not np.array_equal(ids,original[order]) or targets.shape!=ids.shape
            or not np.array_equal(targets,arrays['target_tokens'][order,VARIANTS.index(rule_name)])):
        raise ValueError('Real full TRAIN targets differ from same-rule audited costs')
    return dict(rows=len(ids),rule_name=rule_name,joined_by='canonical traj_id',
        all_target_token_counts_equal=True,actual_budget_matched=False,
        limitation='Target length equality to own boundary audit only; not equal cost to another method or actual inference budget.')


def require_train_cost(corpus,dataset,path,*,rule_name,rules_config):
    """Given-route only; destination has its explicit one-road+EOS target."""
    e=corpus.evidence;path=Path(path).resolve();v=e.record(path)
    if (v.get('kind')!='stage3_e5_cost_terminal_verification' or v.get('status')!='passed'
            or v.get('city')!=corpus.record['city'] or v.get('complete_unique_train_ids')!=len(dataset)
            or v.get('all_source_output_code_sha_equal') is not True
            or v.get('all_saved_statistics_recomputed') is not True):
        raise ValueError('Passed complete same-city E5 cost verification required')
    e.check(ROOT/'src/htp_reproduction/verify_stage3_e5_cost.py',v['code_sha256'])
    root=Path(v['source_run']).resolve();e.check(root/'run.json',v['producer_run_sha256'])
    run=e.record(root/'run.json')
    if (run.get('kind')!='stage3_e5_full_train_rule_cost_preparation' or run.get('status')!='completed'
            or run.get('seed')!=42 or run.get('city')!=corpus.record['city']
            or run.get('experiment_id')!=v['experiment_id'] or run.get('git_revision')!=v['producer_git']
            or run.get('rule_config')!=json.loads(Path(rules_config).read_text())):
        raise ValueError('Cost preparation rule/source identity differs')
    for key in ['source_sha256','cache_sha256','tokenizer_sha256','source_code_sha256','output_sha256']:
        if not run.get(key):raise ValueError('Incomplete cost evidence')
        pin_hashes(e,run[key],root=root if key=='output_sha256' else ROOT)
    with np.load(root/'train_layout_costs.npz',allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    validate_arrays(run,arrays,dataset.canonical_ids)
    result=compare_train_cost(dataset.canonical_ids,dataset.target_tokens,arrays,rule_name)
    result.update(verification=str(path),verification_sha256=e.hashes[str(path)],producer_run=str(root),
        producer_run_sha256=v['producer_run_sha256'])
    return result
