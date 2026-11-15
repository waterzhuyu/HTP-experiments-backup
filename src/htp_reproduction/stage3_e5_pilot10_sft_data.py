"""Own terminal-verified10% TRAIN data, canonical ID indexing and token ledger."""
from collections import OrderedDict
from numbers import Integral
import numpy as np
import pyarrow.parquet as pq

from .common import sha256
from .stage234_pilot10 import POLICY, SPLITS
from .stage3_e5_pilot10_cost import owned, VARIANTS
from .stage3_e5_pilot10_training import no_live_output, LAYOUTS
from .stage3_e5_pilot10_task_corpus import pin, verify_code
from .verify_stage3_e5_pilot10_task_corpus import SOURCES as TERMINAL_SOURCES
from .stage2_sft_data import VerifiedTaskDataset
from .stage2_sft_run import index_digest


def require_terminal_verification(corpus,path):
    path=owned(path);no_live_output(path);path=path/'run.json';e=corpus.evidence;baseline=e.hashes.copy();r=corpus.record;v=e.record(path)
    required=dict(kind='stage3_e5_pilot10_task_terminal_verification',experiment_id=path.parent.name,status='passed',seed=42,
        population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        corpus=str(corpus.path),source_experiment_id=r['experiment_id'],source_git_revision=r['git_revision'],
        source_run_sha256=sha256(corpus.path/'run.json'),
        **{k:r[k] for k in ['city','layout','task','counts','model_provenance','selected_unique_coverage','rule','model_terminal','encoding_terminal']})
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


class VerifiedE5Pilot10TaskDataset(VerifiedTaskDataset):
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
    if dataset.split!='train':raise ValueError('Only selected TRAIN token ledger allowed')
    if task not in {'given_route','destination'}:raise ValueError('Known task required')
    if task=='destination' and np.any(dataset.target_tokens!=2):raise ValueError('Destination is road plus EOS')
    return dict(rows=len(dataset),selected_train_only=True,all_lengths_from_passed_text_token_terminal=True,
        per_epoch_supervised_tokens=int(dataset.target_tokens.sum()),
        two_epoch_supervised_tokens=2*int(dataset.target_tokens.sum()),
        per_epoch_unpadded_context_tokens=int((dataset.prefix_tokens+dataset.target_tokens).sum()),
        actual_budget_matched=False,
        limitation='Own selected population token ledger; no full-TRAIN cost reuse or cross-method compute equivalence. Actual padding/runtime measured by training/inference separately.')


def require_selected_train_cost(corpus,dataset,cost_run,layout):
    """Compare own authenticated pilot cost array by canonical ID, not full cost."""
    if dataset.split!='train' or layout not in LAYOUTS or corpus.record['layout']!=layout:
        raise ValueError('Own explicit selected TRAIN layout required')
    if corpus.record['task']=='destination':
        if np.any(dataset.target_tokens!=2):raise ValueError('Destination must be road plus EOS')
        return dict(applicable=False,reason='Destination road+EOS target; generation cost does not apply',actual_budget_matched=False)
    path=owned(cost_run);e=corpus.evidence
    # load_export has already authenticated this cost through the own100epoch model.
    # Require its existing digest; never introduce an unbound alternate cost source.
    for file in [path/'run.json',path/'train_layout_costs.npz']:
        if str(file) not in e.hashes:raise ValueError('Selected cost absent from authenticated model chain')
        e.check(file,e.hashes[str(file)])
    with np.load(path/'train_layout_costs.npz',allow_pickle=False) as z:
        ids=z['traj_ids'];targets=z['target_tokens']
    if (ids.dtype.kind not in 'iu' or ids.shape!=dataset.canonical_ids.shape
            or not np.array_equal(ids,dataset.canonical_ids) or targets.dtype.kind not in 'iu'
            or targets.shape!=(len(dataset),len(VARIANTS))
            or not np.array_equal(targets[:,VARIANTS.index(layout)],dataset.target_tokens)):
        raise ValueError('Selected TRAIN IDs/target lengths differ from own layout cost')
    return dict(applicable=True,cost_run=str(path),cost_run_sha256=e.hashes[str(path/'run.json')],
        arrays_sha256=e.hashes[str(path/'train_layout_costs.npz')],layout=layout,rows=len(dataset),
        joined_by='canonical selected traj_id',all_target_token_counts_equal=True,actual_budget_matched=False,
        limitation='Target syntax length equality only; excludes prompt, padding and actual compute')
