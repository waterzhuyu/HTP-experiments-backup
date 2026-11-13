"""Read E5 exports with full identity, grammar, histogram and SHA checks.

This is a consumer validation pass, not an independent model-encoding replay.
"""
import json
import math
from dataclasses import asdict
from pathlib import Path

from .common import ROOT
from .h1_sources import SPLITS
from .stage2_encode_run import new_summary, add_summary, codebook_statistics
from .stage3_e5_encode_run import SOURCES
from .stage3_e5_encoding import validate_encoded_row


class E5EncodedSource:
    def __init__(self,path,source,*,view,expected_rule,expected_model_provenance):
        if view not in {'full_native','prefix80'}:raise ValueError('Explicit E5 view required')
        self.path=Path(path).resolve();self.source=source;self.view=view
        self.evidence=source['evidence'];original=self.evidence.hashes.copy()
        self.record=self.evidence.record(self.path/'run.json');r=self.record
        rule=None if expected_rule is None else asdict(expected_rule)
        if (r.get('kind')!='stage3_e5_full_encoded_corpus' or r.get('status')!='completed'
                or r.get('seed')!=42 or r.get('city')!=source['city'] or r.get('view')!=view
                or r.get('rule')!=rule or r.get('counts')!=source['counts']
                or r.get('num_roads')!=source['cfg']['num_roads']
                or r.get('full_unique_coverage')!=sum(source['counts'].values())
                or set(r.get('source_code_sha256',{}))!=set(SOURCES)):
            raise ValueError('Complete matching E5 model/rule/view export required')
        provenance=r.get('model_provenance',{})
        if (provenance.get('kind')!='authenticated_complete_e5_tokenizer'
                or provenance!=expected_model_provenance):
            raise ValueError('Export lacks authenticated complete E5 model')
        for name,digest in original.items():
            if r['source_sha256'].get(name)!=digest:
                raise ValueError('E5 export differs from caller model/data/protocol source chain')
        for name,digest in r['source_sha256'].items():self.evidence.check(name,digest)
        for name,digest in r['source_code_sha256'].items():self.evidence.check(ROOT/name,digest)
        for split in SPLITS:
            m=r['splits'][split];n=source['counts'][split]
            if (m.get('status')!='completed' or m.get('full_unique_coverage') is not True
                    or m.get('expected')!=n or m.get('summary',{}).get('samples')!=n
                    or len(m.get('chunks',[]))!=math.ceil(n/2048)):
                raise ValueError('All frozen E5 encoded splits must be complete')

    def chunks(self,split):
        if split not in SPLITS:raise ValueError('Unknown frozen split')
        expected=set(self.source['ids'][split].tolist());seen=set();summary=new_summary()
        for i,chunk in enumerate(self.record['splits'][split]['chunks']):
            path=self.path/split/f'chunk_{i:06d}.jsonl'
            if Path(chunk['path']).resolve()!=path:raise ValueError('E5 shard path outside split layout')
            self.evidence.check(path,chunk['sha256'])
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            if len(rows)!=chunk['rows'] or len(rows)!=min(2048,len(expected)-len(seen)):
                raise ValueError('E5 exported shard population differs')
            for row in rows:
                validate_encoded_row(row,view=self.view,num_roads=self.source['cfg']['num_roads'])
                trip=row['traj_id']
                if trip not in expected or trip in seen:raise ValueError('Duplicate/out-of-split E5 encoded trip')
                seen.add(trip)
            add_summary(summary,rows)
            yield rows
        if seen!=expected:raise ValueError('Incomplete frozen E5 encoded split')
        summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
        if summary!=self.record['splits'][split]['summary']:
            raise ValueError('E5 row-replayed summary differs from producer manifest')
        self.evidence.recheck()
