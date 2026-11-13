"""Authenticate full task shards before training or terminal validation."""
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT
from .h1_sources import SPLITS
from .stage2_task_corpus import SCHEMA,sft_example


class TaskCorpus:
    def __init__(self,path,source,*,variant,task):
        self.path=Path(path).resolve();self.source=source;self.evidence=source['evidence']
        baseline=self.evidence.hashes.copy();self.record=self.evidence.record(self.path/'run.json');r=self.record
        if (r.get('kind')!='stage2_full_task_corpus' or r.get('status')!='completed' or r.get('seed')!=42
                or r.get('city')!=source['city'] or r.get('variant')!=variant or r.get('task')!=task
                or variant not in ['E3-a','E3-b','E3-c'] or task not in ['given_route','destination']
                or r.get('view')!=('prefix80' if task=='destination' else 'full_native')
                or r.get('counts')!=source['counts'] or r.get('num_roads')!=source['cfg']['num_roads']
                or r.get('full_unique_coverage')!=sum(source['counts'].values())):
            raise ValueError('Completed matching-city/variant/task full corpus required')
        if any(r['source_sha256'].get(k)!=v for k,v in baseline.items()):raise ValueError('Task corpus source chain differs')
        for name,digest in r['source_sha256'].items():self.evidence.check(name,digest)
        for name,digest in r['source_code_sha256'].items():self.evidence.check(ROOT/name,digest)
        if type(r.get('context_capacity')) is not int or r['context_capacity']<1:raise ValueError('Invalid context capacity')
        if set(r['splits'])!=set(SPLITS):raise ValueError('All frozen splits required')
        required={'shared_vocabulary.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json'}
        for split in SPLITS:
            m=r['splits'][split];n=source['counts'][split]
            if (m.get('status')!='completed' or m.get('full_unique_coverage') is not True
                    or m.get('samples')!=n or m.get('expected')!=n
                    or len(m['shards'])!=math.ceil(n/1024)):
                raise ValueError('Incomplete full task split')
            for i,shard in enumerate(m['shards']):
                relative=f'{split}/chunk_{i:06d}.parquet';required.add(relative)
                if (Path(shard['path']).resolve()!=self.path/relative or shard['rows']!=min(1024,n-1024*i)
                        or r['output_sha256'].get(relative)!=shard['sha256']):
                    raise ValueError('Task shard layout or fingerprint differs')
        if not required.issubset(r['output_sha256']):raise ValueError('Missing task output fingerprints')
        actual={str(p.relative_to(self.path)) for p in self.path.rglob('*') if p.is_file() and p.name!='run.json'}
        if actual!=set(r['output_sha256']):raise ValueError('Missing/unrecorded task output file')
        for name,digest in r['output_sha256'].items():
            path=(self.path/name).resolve()
            if not path.is_relative_to(self.path):raise ValueError('Output outside task artifact')
            self.evidence.check(path,digest)

    def chunks(self,split):
        if split not in SPLITS:raise ValueError('Unknown frozen split')
        r=self.record;expected=set(self.source['ids'][split].tolist());seen=set();total=0
        for shard in r['splits'][split]['shards']:
            path=Path(shard['path']);self.evidence.check(path,shard['sha256']);table=pq.read_table(path)
            if not table.schema.equals(SCHEMA,check_metadata=False) or table.num_rows!=shard['rows']:
                raise ValueError('Stored task schema/row count differs')
            rows=table.to_pylist()
            for row in rows:
                trip=row['traj_id'];example=sft_example(row)
                if type(trip) is not int or trip not in expected or trip in seen:raise ValueError('Repeated/out-of-split task trip')
                if (len(example['input_ids'])>r['context_capacity']
                        or any(v>=r['vocabulary']['vocabulary_size'] for v in example['input_ids'])
                        or any(not isinstance(row[k],str) or not row[k] for k in ['prompt','answer','match_status'])):
                    raise ValueError('Invalid complete task example')
                seen.add(trip)
            total+=len(rows);yield rows
        if seen!=expected or total!=len(expected):raise ValueError('Incomplete unique task coverage')


def compare_train_cost(ids,prefix,target,arrays,variant):
    """Join by trip ID; native cost order and task shard order need not agree."""
    ids=np.asarray(ids);order=np.argsort(arrays['traj_ids']);sorted_ids=arrays['traj_ids'][order]
    if len(ids)!=len(sorted_ids) or not np.array_equal(np.sort(ids),sorted_ids):
        raise ValueError('Cost comparison requires complete unique TRAIN')
    indices=order[np.searchsorted(sorted_ids,ids)]
    for values,name in [(prefix,'prefix_tokens'),(target,variant+'_target_tokens'),
            (np.asarray(prefix)+np.asarray(target),variant+'_context_tokens')]:
        if not np.array_equal(values,arrays[name][indices]):raise ValueError('Actual task token counts differ from full cost audit')
    return dict(rows=len(ids),joined_by='traj_id',all_prefix_target_context_counts_equal=True)
