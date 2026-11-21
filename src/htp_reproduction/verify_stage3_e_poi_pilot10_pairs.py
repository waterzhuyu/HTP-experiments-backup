"""Independently replay all Porto POI feature positions and original labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage2_text import assistant_prefix
from .stage3_e5_pilot10_training import code_paths, verify_code


KIND = 'stage3_porto_e_poi_pilot10_paired_verification'
ENTRY = ROOT / 'src/htp_reproduction/stage3_e_poi_pilot10_pairs.py'
CONFIG = 'configs/stage3_porto_e_poi_pair.json'
FIELDS = ('total', 'amenity', 'shop', 'tourism', 'leisure')
CUTS = (1, 2, 4, 8, 16)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def source_arg(receipt, field, e):
    argv = receipt['command']
    root = owned(Path(argv[argv.index('--' + field) + 1]))
    manifest = root / 'run.json'
    e.check(manifest, receipt['source_sha256'][str(manifest)])
    return root, e.record(manifest)


def read_shard(info, root, index, e):
    path = Path(info['path']).resolve()
    name = str(path.relative_to(root))
    if index[name] != info['sha256']:
        raise ValueError('Corpora disagree about the authenticated shard')
    e.check(path, info['sha256'])
    r = pq.read_table(path).to_pylist()
    if len(r) != info['rows']:
        raise ValueError('POI replay shard row count changed')
    return r


def vectors(task, original_prompt, counts):
    road_text = (original_prompt.split(', mainly passing through ', 1)[0] if task == 'given_route'
                 else original_prompt.split('\nObserved trajectory: ', 1)[1].rsplit('\nOutput one road token.', 1)[0])
    road_ids = [int(x) for x in re.findall(r'<road_(\d+)>', road_text)]
    if not road_ids and (task != 'next_road' or road_text != '<match_failed>'):
        raise ValueError('No public observed road IDs for a matched prefix')
    masks = ''.join(f'<poi_{f}_mask>' for _ in road_ids for f in FIELDS)
    actual = ''.join(f'<poi_{f}_{sum(value>=cut for cut in CUTS)}>'
                     for i in road_ids for f, value in zip(FIELDS, counts[i].tolist(), strict=True))
    return masks, actual, len(road_ids), int(any(counts[i, 0] for i in road_ids))


def verify_layout(before, control, active, indexes, task, supported, tok, counts):
    n = len(before)
    if n != len(control) or n != len(active):
        raise ValueError('Pair changed original requested rows')
    tail = '\nHistoric POI counts within 500 m for each observed road in sequence (total, amenity, shop, tourism, leisure):\n'
    for old, m, p in zip(before, control, active, strict=True):
        a, b, roads, positive = vectors(task, old['prompt'], counts)
        base = old['prompt'] + tail
        if roads == 0:
            a = b = 'Unavailable for this observed prefix.'
        label = 'answer' if supported else 'reason'
        if (m['prompt'] != base+a or p['prompt'] != base+b
                or any(old[k] != m[k] or old[k] != p[k] for k in ('traj_id', 'match_status', label))
                or m['prefix_tokens'] != p['prefix_tokens']):
            raise ValueError('POI replay changed original prompt, labels, eligibility, or actual length')
        indexes.update(observed_road_occurrences=roads, positive_historical_poi_rows=positive,
                       poiless_prefix_rows=int(roads==0))
        indexes['rows'] += 1
        if supported:
            e = old['input_ids'][old['prefix_tokens']:]
            if (e != m['input_ids'][m['prefix_tokens']:] or e != p['input_ids'][p['prefix_tokens']:]
                    or m['target_tokens'] != len(e) or p['target_tokens'] != len(e)):
                raise ValueError('Source, control and POI targets must be identical')
            indexes['target_tokens'] += len(e)
    for branch in (control, active):
        actual = tok([assistant_prefix(x['prompt']) for x in branch], add_special_tokens=True)['input_ids']
        if actual != [x['input_ids'][:x['prefix_tokens']] for x in branch]:
            raise ValueError('Regenerated actual Qwen input IDs changed')


def verify(a, e):
    e.check(a.corpus/'run.json', a.corpus_sha256)
    r = e.record(a.corpus/'run.json')
    if any(r.get(k) != v for k, v in dict(kind='stage3_porto_e_poi_pilot10_paired_corpus',
          status='completed', city='porto', variant='E3-c', seed=42, test_dispatch_allowed=False).items()):
        raise ValueError('Completed paired Porto E-POI producer required')
    verify_code(r, e, paths=sorted({*code_paths(ENTRY), CONFIG}))
    for name, digest in r['output_sha256'].items():
        path = (a.corpus / name).resolve()
        if not path.is_relative_to(a.corpus):
            raise ValueError('Output escapes its producer directory')
        e.check(path, digest)
    d6, hist = source_arg(r, 'poi-audit', e)
    array = d6 / 'road_poi_counts.npz'
    e.check(array, hist['output_sha256'][array.name])
    with np.load(array, allow_pickle=False) as f:
        counts = np.column_stack([f['total'], *[f['counts_by_key'][:, hist['category_order'].index(x)]
                                                for x in FIELDS[1:]]])
    tok = AutoTokenizer.from_pretrained(a.corpus/'tokenizer', local_files_only=True, trust_remote_code=False)
    stats = {}
    for task in ('given_route', 'next_road'):
        original_root, original = source_arg(r, task.replace('_', '-'), e)
        for split in ('train', 'validation'):
            original_split = original['splits'][split].get(task, original['splits'][split])
            pair = r['results'][task][split]
            counter = Counter()
            for key in ('shards', 'unsupported_shards'):
                group = original_split.get(key, [])
                masked = pair['arms']['masked'][key]
                poi = pair['arms']['poi'][key]
                for before, control, active in zip(group, masked, poi, strict=True):
                    src = read_shard(before, original_root, original['output_sha256'], e)
                    m = read_shard(control, a.corpus, r['output_sha256'], e)
                    p = read_shard(active, a.corpus, r['output_sha256'], e)
                    verify_layout(src, m, p, counter, task, key=='shards', tok, counts)
            measure = pair['summary']
            names = ('observed_road_occurrences', 'positive_historical_poi_rows', 'poiless_prefix_rows')
            if (counter['rows'] != measure['requested'] or
                    counter['target_tokens'] != measure['per_arm_total_supervised_tokens']
                    or any(counter[n] != measure.get(n, 0) for n in names)):
                raise ValueError('Independent count and original pair receipt disagree')
            stats[task + '/' + split] = dict(counter)
    e.recheck()
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--corpus-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU-only E-POI verification')
    a.corpus, a.output = owned(a.corpus), owned(a.output)
    git = revision()
    hashes = {n: sha256(ROOT/n) for n in code_paths(__file__)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        f.write('{}\n')
    e = Evidence()
    r = dict(kind=KIND, status='running', git_revision=git, checked_corpus=str(a.corpus),
             checked_run_sha256=a.corpus_sha256, gpu_hours=0, seed=42, test_dispatch_allowed=False,
             started_utc=utcnow(), source_code_sha256=hashes,
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output, r)
    try:
        r['checked'] = verify(a, e)
        if any(sha256(ROOT/n) != h for n,h in hashes.items()):
            raise ValueError('Verification code changed during E-POI replay')
        r.update(status='passed', source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = utcnow()
        dump_json(a.output, r)


if __name__ == '__main__':
    main()
