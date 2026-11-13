"""Authenticate complete real-code exports before constructing task examples."""
import json
import math
from pathlib import Path

import numpy as np

from .common import ROOT,sha256
from .h1_sources import SPLITS
from .stage2_codec import parse_segments
from .stage2_text import observed_prefix_text


def native_text(row,*,variant,num_roads):
    if variant not in {'E3-b','E3-c'} or row.get('view')!='full_native' or row.get('status')!='encoded':
        raise ValueError('Real full-native new tokenizer row required')
    segments=parse_segments(row['input_text'],variant=variant,num_roads=num_roads,given_route=row['route'])
    codes=[list(unit.code) for segment in segments for unit in segment.units]
    if codes!=row['codes'] or len(codes)!=len(row['block_counts']) or sum(row['block_counts'])!=row['selected_points']:
        raise ValueError('Native exported codes/text/point support differ')
    if variant=='E3-b' and [u.length for s in segments for u in s.units]!=row['block_counts']:
        raise ValueError('E3-b emitted count differs from its native support')
    return row['input_text']


class EncodedSource:
    def __init__(self,path,source,*,variant,view):
        self.path=Path(path).resolve();self.source=source;self.variant=variant;self.view=view
        self.evidence=source['evidence'];original_hashes=self.evidence.hashes.copy()
        self.record=self.evidence.record(self.path/'run.json');r=self.record
        if (r.get('kind')!='stage2_full_encoded_corpus' or r.get('status')!='completed' or r.get('seed')!=42
                or r.get('city')!=source['city'] or r.get('variant')!=variant or r.get('view')!=view
                or r.get('counts')!=source['counts'] or r.get('full_unique_coverage')!=sum(source['counts'].values())
                or r.get('num_roads')!=source['cfg']['num_roads']):
            raise ValueError('Complete matching-city/variant/view full encoded artifact required')
        # Compare the original corpus/data provenance before adding export-only inputs.
        for name,digest in original_hashes.items():
            if r['source_sha256'].get(name)!=digest:
                raise ValueError('Export source chain differs')
        for name,digest in r['source_sha256'].items():self.evidence.check(name,digest)
        for name,digest in r['source_code_sha256'].items():self.evidence.check(ROOT/name,digest)
        for split in SPLITS:
            m=r['splits'][split];n=source['counts'][split]
            if (m.get('status')!='completed' or not m.get('full_unique_coverage') or m.get('expected')!=n
                    or m.get('summary',{}).get('samples')!=n or len(m.get('chunks',[]))!=math.ceil(n/2048)):
                raise ValueError('All frozen encoded splits must be complete')

    def chunks(self,split):
        if split not in SPLITS:raise ValueError('Unknown frozen split')
        seen=set();expected=set(self.source['ids'][split].tolist());total=0
        for i,chunk in enumerate(self.record['splits'][split]['chunks']):
            path=self.path/split/f'chunk_{i:06d}.jsonl'
            if Path(chunk['path']).resolve()!=path:raise ValueError('Export shard outside expected split layout')
            self.evidence.check(path,chunk['sha256'])
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            if len(rows)!=chunk['rows'] or len(rows)!=min(2048,len(expected)-total):
                raise ValueError('Encoded chunk row population differs')
            for row in rows:
                trip=row['traj_id']
                if type(trip) is not int or trip not in expected or trip in seen:raise ValueError('Repeated/out-of-split exported trip')
                seen.add(trip)
                text=(native_text(row,variant=self.variant,num_roads=self.source['cfg']['num_roads'])
                    if self.view=='full_native' else observed_prefix_text(row,variant=self.variant,num_roads=self.source['cfg']['num_roads']))
                if text!=row['input_text']:raise ValueError('Exported input text differs from its actual code serialization')
            total+=len(rows);yield rows
        if seen!=expected or total!=len(expected):raise ValueError('Incomplete full exported split')
        self.evidence.recheck()
