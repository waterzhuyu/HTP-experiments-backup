"""Canonical selected TRAIN/VAL task reader; terminal text rebuild is separate."""
import math
from pathlib import Path
import pyarrow.parquet as pq

from .stage234_pilot10 import POLICY, SPLITS
from dataclasses import asdict
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_training import rule_for, no_live_output
from .stage3_e5_task_corpus import answer_tokens
from .stage3_e5_pilot10_task_corpus import verify_code, pin, view_for
from .stage2_task_corpus import SCHEMA, sft_example, summarize_lengths


class E5Pilot10TaskCorpus:
    def __init__(self,path,source,*,task,layout,expected_model_provenance,expected_certificates,encoded,tokenizer,model,matching=None,labels=None):
        self.path=owned(path);no_live_output(self.path);self.source=source;self.evidence=source['evidence'];before=self.evidence.hashes.copy()
        self.record=self.evidence.record(self.path/'run.json');r=self.record
        required=dict(kind='stage3_e5_pilot10_task_corpus',status='completed',city=source['city'],layout=layout,
            task=task,seed=42,population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,batch_size=1024,
            full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
            counts=source['counts'],num_roads=source['cfg']['num_roads'],view=view_for(task),
            selected_unique_coverage=sum(source['counts'].values()),population_manifest=str(source['population_manifest']),
            source_corpus=str(source['parent_corpus']),encoded_artifact=str(owned(encoded)),tokenizer_run=str(owned(tokenizer)),
            tokenizer_base=str(Path(model).resolve()),matching_path=None if matching is None else str(owned(matching)),
            labels_artifact=None if labels is None else str(owned(labels)))
        if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in required.items()):raise ValueError('Exact own pilot task contract required')
        if r.get('experiment_id')!=self.path.name or set(r.get('splits',{}))!=set(SPLITS):raise ValueError('Task path/two-split layout differs')
        proof=r.get('model_provenance',{})
        if (proof!=expected_model_provenance or proof.get('kind')!='authenticated_e5_pilot10_tokenizer'
                or proof.get('layout')!=layout or proof.get('city')!=source['city']):raise ValueError('Own pilot model proof required')
        rule=rule_for(layout)
        if (r.get('rule')!=(None if rule is None else asdict(rule))
                or set(expected_certificates)!={'rule','model_terminal','encoding_terminal'}
                or any(r.get(k)!=v for k,v in expected_certificates.items())):
            raise ValueError('Own E5 rule and terminal certificates required')
        if (task=='destination')!=(labels is not None) or (task=='destination')!=(matching is not None):raise ValueError('Task inputs differ')
        for name,digest in before.items():
            if r.get('source_sha256',{}).get(name)!=digest:raise ValueError('Task differs from caller model/data/encoding')
        verify_code(r,self.evidence);pin(self.evidence,r['source_sha256'])
        capacity=r.get('context_capacity');size=r.get('vocabulary',{}).get('vocabulary_size')
        if type(capacity) is not int or capacity<1 or type(size) is not int or size<1:raise ValueError('Positive context/vocabulary required')
        files={str(p.relative_to(self.path)) for p in self.path.rglob('*') if p.is_file() and p!=self.path/'run.json'}
        if files!=set(r.get('output_sha256',{})):raise ValueError('Task output inventory differs')
        for name in files:
            if not (self.path/name).resolve().is_relative_to(self.path):raise ValueError('Output escaped task root')
        pin(self.evidence,r['output_sha256'],self.path)
        for split in SPLITS:
            m=r['splits'][split];n=source['counts'][split]
            if (m.get('status')!='completed' or m.get('selected_unique_coverage') is not True
                    or m.get('samples')!=n or m.get('expected')!=n or len(m.get('shards',[]))!=math.ceil(n/1024)):
                raise ValueError('Incomplete selected task shards')

    def chunks(self,split):
        if split not in SPLITS:raise ValueError('Pilot task reader forbids TEST')
        r=self.record;expected=self.source['ids'][split].tolist();cursor=0
        lengths={k:[] for k in ['prefix','target','context']};statuses={}
        for i,item in enumerate(r['splits'][split]['shards']):
            path=self.path/split/f'chunk_{i:06d}.parquet'
            if Path(item['path']).resolve()!=path or item['sha256']!=r['output_sha256'][str(path.relative_to(self.path))]:
                raise ValueError('Task shard location/SHA differs')
            self.evidence.check(path,item['sha256']);table=pq.read_table(path)
            if not table.schema.equals(SCHEMA,check_metadata=False):raise ValueError('Task Arrow schema differs')
            rows=table.to_pylist()
            if (len(rows)!=item['rows'] or len(rows)!=min(1024,len(expected)-cursor)
                    or [x['traj_id'] for x in rows]!=expected[cursor:cursor+1024]):raise ValueError('Canonical task ID/order/tail differs')
            for x in rows:
                if any(not isinstance(x[k],str) for k in ['prompt','answer','match_status']):raise ValueError('Task text fields required')
                sft_example(x)
                if (len(x['input_ids'])>r['context_capacity'] or any(type(t) is not int or not 0<=t<r['vocabulary']['vocabulary_size'] for t in x['input_ids'])):
                    raise ValueError('Task token/context invalid')
                if x['target_tokens']!=answer_tokens(x['answer'],task=r['task'],num_roads=r['num_roads']):
                    raise ValueError('E5 answer grammar/token count differs')
                allowed={'full_native'} if r['task']=='given_route' else {'matched','unmatched_no_candidate','unmatched_disconnected'}
                if x['match_status'] not in allowed:raise ValueError('Invalid task match status')
                lengths['prefix'].append(x['prefix_tokens']);lengths['target'].append(x['target_tokens']);lengths['context'].append(len(x['input_ids']))
                s=x['match_status'];statuses[s]=statuses.get(s,0)+1
            cursor+=len(rows);yield rows
        if cursor!=len(expected):raise ValueError('Incomplete canonical task consumption')
        m=r['splits'][split]
        if statuses!=m['status_counts'] or {k:summarize_lengths(v) for k,v in lengths.items()}!=m['token_lengths']:
            raise ValueError('Task token/failure accounting differs')
        self.evidence.recheck()
