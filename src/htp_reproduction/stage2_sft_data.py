"""Bounded-memory random access to terminal-verified full SFT task data."""
from bisect import bisect_right
from collections import OrderedDict
from numbers import Integral
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .common import sha256
from .h1_sources import SPLITS
from .stage2_task_corpus import sft_example


def require_terminal_verification(corpus,path):
    """Training must not mistake producer completion for verified task data."""
    path=Path(path);v=corpus.evidence.record(path);r=corpus.record
    if (v.get('kind')!='stage2_task_corpus_terminal_verification' or v.get('status')!='passed'
            or v.get('source_experiment_id')!=r['experiment_id'] or v.get('source_git_revision')!=r['git_revision']
            or v.get('source_run_sha256')!=sha256(corpus.path/'run.json')
            or any(v.get(k)!=r[k] for k in ['city','variant','task','full_unique_coverage'])
            or set(v.get('splits',{}))!=set(SPLITS)):
        raise ValueError('Passed terminal verification of this exact task corpus required')
    for split in SPLITS:
        s=v['splits'][split]
        if (s.get('rows')!=r['counts'][split] or s.get('complete_unique_ids') is not True
                or s.get('all_text_and_token_boundaries_verified') is not True):
            raise ValueError('Terminal verification lacks complete split/token evidence')
    # Existing given-route cost scans cover full TRAIN for all three variants.
    if r['task']=='given_route':
        c=v['splits']['train'].get('cost_audit_crosscheck',{})
        if c.get('rows')!=r['counts']['train'] or c.get('all_prefix_target_context_counts_equal') is not True:
            raise ValueError('Given-route training requires full TRAIN cost crosscheck')
    baseline=corpus.evidence.hashes.copy();baseline.pop(str(path.resolve()),None)
    if any(v['verified_artifact_sha256'].get(k)!=digest for k,digest in baseline.items()):
        raise ValueError('Verified task input/output fingerprints differ')
    for name,digest in v['verified_artifact_sha256'].items():corpus.evidence.check(name,digest)
    return v


class VerifiedTaskDataset(Dataset):
    def __init__(self,corpus,split,verification,*,cache_shards=None):
        if split not in SPLITS or (cache_shards is not None and (type(cache_shards) is not int or cache_shards<1)):
            raise ValueError('Known split and positive bounded cache required')
        require_terminal_verification(corpus,verification)
        self.corpus=corpus;self.split=split;self.cache=OrderedDict()
        self.shards=corpus.record['splits'][split]['shards'];self.ends=np.cumsum([s['rows'] for s in self.shards]).tolist()
        # Default retains at most the complete compact Arrow token columns, not
        # Python lists for all samples. A tiny shard cache would repeatedly
        # decompress the corpus under a uniform full-epoch random permutation.
        self.cache_shards=len(self.shards) if cache_shards is None else cache_shards
        if not self.ends or self.ends[-1]!=corpus.record['counts'][split]:raise ValueError('Incomplete dataset index')

    def __len__(self):return self.ends[-1]

    def _row(self,index):
        if not isinstance(index,Integral) or isinstance(index,bool) or not 0<=index<len(self):raise IndexError(index)
        shard_index=bisect_right(self.ends,int(index));offset=int(index)-(self.ends[shard_index-1] if shard_index else 0)
        if shard_index not in self.cache:
            shard=self.shards[shard_index];self.corpus.evidence.check(shard['path'],shard['sha256'])
            table=pq.read_table(shard['path'],columns=['traj_id','input_ids','prefix_tokens','target_tokens'])
            if table.num_rows!=shard['rows']:raise ValueError('Dataset shard row count changed')
            self.cache[shard_index]=table
            if len(self.cache)>self.cache_shards:self.cache.popitem(last=False)
        self.cache.move_to_end(shard_index)
        return self.cache[shard_index].slice(offset,1).to_pylist()[0]

    def __getitem__(self,index):return sft_example(self._row(index))

    def trip_id(self,index):return self._row(index)['traj_id']


def full_epoch_update_indices(samples,*,epoch,seed=42,effective_batch=64):
    """One deterministic permutation per epoch; retain the smaller last update."""
    if (type(samples) is not int or samples<1 or type(epoch) is not int or epoch<0
            or seed!=42 or type(effective_batch) is not int or effective_batch<1):
        raise ValueError('Full positive population, seed42 and valid epoch/batch required')
    generator=torch.Generator(device='cpu');generator.manual_seed(seed+epoch)
    indices=torch.randperm(samples,generator=generator).tolist()
    for offset in range(0,samples,effective_batch):yield indices[offset:offset+effective_batch]
