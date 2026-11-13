"""Authenticate E5 task shards without pretending they are E3-c artifacts."""
from dataclasses import asdict
import math
from pathlib import Path

from .common import ROOT
from .h1_sources import SPLITS
from .stage2_task_source import TaskCorpus
from .stage3_e5_task_corpus import SOURCES, TASKS, answer_tokens, pin_hashes


class E5TaskCorpus(TaskCorpus):
    """Reuse the schema/ID/boundary reader; authenticate E5 provenance here."""

    def __init__(self,path,source,*,task,expected_rule,expected_model_provenance):
        self.path=Path(path).resolve();self.source=source;self.evidence=source['evidence']
        original=self.evidence.hashes.copy()
        self.record=self.evidence.record(self.path/'run.json');r=self.record
        rule=None if expected_rule is None else asdict(expected_rule)
        if (task not in TASKS or r.get('kind')!='stage3_e5_full_task_corpus'
                or r.get('status')!='completed' or r.get('seed')!=42 or r.get('variant')!='E5'
                or r.get('task')!=task or r.get('city')!=source['city'] or r.get('rule')!=rule
                or r.get('view')!=('prefix80' if task=='destination' else 'full_native')
                or r.get('counts')!=source['counts'] or r.get('num_roads')!=source['cfg']['num_roads']
                or r.get('full_unique_coverage')!=sum(source['counts'].values())
                or r.get('batch_size')!=1024 or set(r.get('source_code_sha256',{}))!=set(SOURCES)):
            raise ValueError('Completed full matching E5 rule/task corpus required')
        if (r.get('model_provenance')!=expected_model_provenance
                or expected_model_provenance.get('kind')!='authenticated_complete_e5_tokenizer'):
            raise ValueError('Task corpus uses a different E5 model/protocol')
        if any(r['source_sha256'].get(k)!=v for k,v in original.items()):
            raise ValueError('E5 task source chain differs')
        pin_hashes(self.evidence,r['source_sha256'])
        pin_hashes(self.evidence,r['source_code_sha256'],root=ROOT)
        if (type(r.get('context_capacity')) is not int or r['context_capacity']<1
                or type(r.get('vocabulary',{}).get('vocabulary_size')) is not int
                or r['vocabulary']['vocabulary_size']<1 or set(r['splits'])!=set(SPLITS)):
            raise ValueError('Original context/vocabulary and all frozen splits required')
        required={'shared_vocabulary.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json'}
        for split in SPLITS:
            m=r['splits'][split];n=source['counts'][split]
            if (m.get('status')!='completed' or m.get('full_unique_coverage') is not True
                    or m.get('samples')!=n or m.get('expected')!=n or len(m.get('shards',[]))!=math.ceil(n/1024)):
                raise ValueError('Incomplete full E5 task split')
            for i,shard in enumerate(m['shards']):
                relative=f'{split}/chunk_{i:06d}.parquet';required.add(relative)
                if (Path(shard['path']).resolve()!=self.path/relative or shard['rows']!=min(1024,n-1024*i)
                        or r['output_sha256'].get(relative)!=shard['sha256']):
                    raise ValueError('E5 task shard path/population/fingerprint differs')
        if not required.issubset(r['output_sha256']):raise ValueError('Missing required E5 task outputs')
        actual={str(p.relative_to(self.path)) for p in self.path.rglob('*') if p.is_file() and p!=self.path/'run.json'}
        if actual!=set(r['output_sha256']):raise ValueError('Missing or unrecorded E5 task output')
        for name,digest in r['output_sha256'].items():
            path=(self.path/name).resolve()
            if not path.is_relative_to(self.path):raise ValueError('E5 task output outside artifact directory')
            self.evidence.check(path,digest)

    def chunks(self,split):
        task=self.record['task']
        for rows in super().chunks(split):
            for row in rows:
                if row['target_tokens']!=answer_tokens(row['answer'],task=task,num_roads=self.record['num_roads']):
                    raise ValueError('Task answer grammar/atomic token count differs')
                allowed={'full_native'} if task=='given_route' else {'matched','unmatched_no_candidate','unmatched_disconnected'}
                if row['match_status'] not in allowed:
                    raise ValueError('Unexpected task input status')
            yield rows
        self.evidence.recheck()
