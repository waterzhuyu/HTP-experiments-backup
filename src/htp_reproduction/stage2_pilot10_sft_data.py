"""Own terminal-verified10% TRAIN data, canonical ID indexing and token ledger."""
from collections import OrderedDict
from numbers import Integral
import numpy as np
import pyarrow.parquet as pq

from .common import sha256
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin, verify_code
from .verify_stage2_pilot10_task_corpus import SOURCES as TERMINAL_SOURCES
from .stage2_sft_data import VerifiedTaskDataset
from .stage2_sft_run import index_digest


def require_terminal_verification(corpus,path):
    path=owned(path);e=corpus.evidence;baseline=e.hashes.copy();r=corpus.record;v=e.record(path)
    required=dict(kind='stage2_pilot10_task_terminal_verification',status='passed',seed=42,
        population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        corpus=str(corpus.path),source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=sha256(corpus.path/'run.json'),
        **{k:r[k] for k in ['city','variant','task','counts','model_provenance','selected_unique_coverage']})
    if any(type(v.get(k)) is not type(x) or v[k]!=x for k,x in required.items()):
        raise ValueError('Passed exact pilot10 task/model/population terminal required')
    if set(v.get('splits',{}))!=set(SPLITS):raise ValueError('Only complete selected TRAIN/VAL terminal allowed')
    for split in SPLITS:
        s=v['splits'][split];m=r['splits'][split]
        if (s.get('rows')!=r['counts'][split] or s.get('selected_unique_coverage') is not True
                or s.get('all_text_and_tokens_rebuilt') is not True or s.get('all_answer_boundaries_verified') is not True
                or s.get('status_counts')!=m['status_counts'] or s.get('token_lengths')!=m['token_lengths']):
            raise ValueError('Pilot terminal lacks complete text/token/denominator evidence')
    baseline.pop(str(path),None)
    if any(v.get('verified_artifact_sha256',{}).get(k)!=x for k,x in baseline.items()):
        raise ValueError('Terminal differs from caller task source/outputs')
    verify_code(v,e,TERMINAL_SOURCES);pin(e,v['verified_artifact_sha256']);return v


class VerifiedPilot10TaskDataset(VerifiedTaskDataset):
    """All selected rows, already canonical; inherited bounded Arrow random reads."""
    def __init__(self,corpus,split,verification,*,cache_shards=None):
        if split not in SPLITS or (cache_shards is not None and (type(cache_shards) is not int or cache_shards<1)):
            raise ValueError('Only selected TRAIN/VAL and positive cache allowed')
        require_terminal_verification(corpus,verification)
        self.corpus=corpus;self.split=split;self.cache=OrderedDict();self.shards=corpus.record['splits'][split]['shards']
        self.ends=np.cumsum([s['rows'] for s in self.shards]).tolist()
        self.cache_shards=len(self.shards) if cache_shards is None else cache_shards
        if not self.ends or self.ends[-1]!=corpus.record['counts'][split]:raise ValueError('Incomplete pilot index')
        ids=[];prefix=[];target=[]
        for shard in self.shards:
            corpus.evidence.check(shard['path'],shard['sha256'])
            table=pq.read_table(shard['path'],columns=['traj_id','prefix_tokens','target_tokens'])
            if table.num_rows!=shard['rows']:raise ValueError('Pilot shard index changed')
            ids.extend(table['traj_id'].to_pylist());prefix.extend(table['prefix_tokens'].to_pylist());target.extend(table['target_tokens'].to_pylist())
        self.canonical_ids=np.asarray(ids,dtype=np.int64);self.physical_ids=self.canonical_ids.copy()
        if (len(ids)!=len(set(ids)) or not np.array_equal(self.canonical_ids,corpus.source['ids'][split])
                or np.any(self.canonical_ids[1:]<=self.canonical_ids[:-1])):raise ValueError('Canonical selected ID/order differs')
        self.canonical_to_physical=np.arange(len(ids),dtype=np.int64)
        self.prefix_tokens=np.asarray(prefix,dtype=np.int64);self.target_tokens=np.asarray(target,dtype=np.int64)
        if (np.any(self.prefix_tokens<1) or np.any(self.target_tokens<1)
                or np.any(self.prefix_tokens+self.target_tokens>corpus.record['context_capacity'])):
            raise ValueError('Positive nontruncated exact lengths required')
        self.order_evidence=dict(policy='Fixed pilot manifest sorted traj_id before seed42+epoch permutation',
            rows=len(self),canonical_traj_ids_sha256=index_digest(self.canonical_ids),
            canonical_to_physical_sha256=index_digest(self.canonical_to_physical),
            prefix_tokens_sha256=index_digest(self.prefix_tokens),target_tokens_sha256=index_digest(self.target_tokens))

    def _row(self,index):
        if not isinstance(index,Integral) or isinstance(index,bool) or not 0<=index<len(self):raise IndexError(index)
        row=super()._row(int(index))
        if (row['traj_id']!=int(self.canonical_ids[index]) or row['prefix_tokens']!=int(self.prefix_tokens[index])
                or row['target_tokens']!=int(self.target_tokens[index])):raise ValueError('Canonical pilot row/length changed')
        return row


def engineering_groups(dataset):
    if len(dataset)<64:raise ValueError('Selected TRAIN must contain at least64 trips')
    indices=np.arange(len(dataset))
    return [np.lexsort((indices,-(dataset.prefix_tokens+dataset.target_tokens)))[:64].tolist(),
        np.lexsort((indices,-dataset.target_tokens))[:64].tolist()]


def training_token_accounting(dataset,task):
    if task not in {'given_route','destination'}:raise ValueError('Known task required')
    if task=='destination' and np.any(dataset.target_tokens!=2):raise ValueError('Destination is road plus EOS')
    return dict(rows=len(dataset),selected_train_only=True,all_lengths_from_passed_text_token_terminal=True,
        per_epoch_supervised_tokens=int(dataset.target_tokens.sum()),
        two_epoch_supervised_tokens=2*int(dataset.target_tokens.sum()),
        per_epoch_unpadded_context_tokens=int((dataset.prefix_tokens+dataset.target_tokens).sum()),
        actual_budget_matched=False,
        limitation='Own selected population token ledger; no full-TRAIN cost reuse or cross-method compute equivalence. Actual padding/runtime measured by training/inference separately.')
