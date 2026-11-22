"""Count the exact target-token rate of one code atom on certified RQ supports."""

import argparse
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_codec import PREFIXES, SIZES
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import required
from .stage2_task_corpus import summarize_lengths
from .stage234_pilot10 import POLICY, SPLITS
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_equant_pilot10_corpus import KIND, __file__ as corpus_module


def count_support(target, ranges):
    ids = np.asarray(target, dtype=np.int64)
    mask = [(ids >= low) & (ids < high) for low, high in ranges]
    starts = np.flatnonzero(mask[0])
    if (not len(starts) or np.any(starts + 3 >= len(ids))
            or any(not np.array_equal(np.flatnonzero(selected), starts + offset)
                   for offset, selected in enumerate(mask))):
        raise ValueError('Expected complete ordered RQ atoms on each support')
    return len(starts)


def run(a, evidence):
    path = a.corpus / 'run.json'
    evidence.check(path, a.corpus_sha256)
    src = json.loads(path.read_bytes())
    required(src, dict(kind=KIND, status='completed', quantizer='rq', seed=42, data_fraction=.1,
                       population_policy=POLICY, task='given_route', test_dispatch_allowed=False))
    verify_code(src, evidence, paths=code_paths(corpus_module))
    vocab_path = a.corpus / 'shared_vocabulary.json'
    evidence.check(vocab_path, src['output_sha256'][vocab_path.name])
    v = json.loads(vocab_path.read_bytes())
    mapping = dict(zip(v['added_tokens'], v['added_ids'], strict=True))
    ranges = []
    for letter, size in zip(PREFIXES, SIZES, strict=True):
        ids = [mapping[f'<{letter}_{i}>'] for i in range(size)]
        if ids != list(range(ids[0], ids[0]+size)):
            raise ValueError('Contiguous RQ layer ID range required')
        ranges.append((ids[0], ids[-1]+1))
    single = [mapping[f'<q_{i}>'] for i in range(512)]
    if single != v['single_codebook_token_ids'] or len(set(single)) != 512 or not v['all_symbols_atomic']:
        raise ValueError('512 certified distinct atomic single-codebook tokens required')

    result = {}
    for split in SPLITS:
        original, packed, support, ids = [], [], [], []
        state = src['splits'][split]
        for s in state['shards']:
            shard = owned(s['path'])
            if not shard.is_relative_to(a.corpus / split):
                raise ValueError('Corpus shard left the certified split')
            evidence.check(shard, src['output_sha256'][str(shard.relative_to(a.corpus))])
            if evidence.hashes[str(shard)] != s['sha256']:
                raise ValueError('Shard SHA disagrees with split')
            for row in pq.read_table(shard, columns=['traj_id', 'input_ids', 'target_tokens']).to_pylist():
                n = row['target_tokens']
                count = count_support(row['input_ids'][-n:], ranges)
                ids.append(row['traj_id'])
                original.append(n)
                packed.append(n - 3 * count)
                support.append(count)
        if (len(ids) != src['counts'][split] or not np.all(np.diff(ids) > 0)
                or summarize_lengths(original) != state['token_lengths']['target']):
            raise ValueError('Seed-fixed sample or source target length changed')
        result[split] = dict(samples=len(ids), supports=sum(support),
                             rq_target_tokens=sum(original), single_target_tokens=sum(packed),
                             target_relative_reduction=1-sum(packed)/sum(original),
                             rq_target_lengths=summarize_lengths(original),
                             single_target_lengths=summarize_lengths(packed),
                             rq_nominal_bits_per_support=26, single_nominal_bits_per_support=9,
                             public_prefix_sha256=state['public_prefix_sha256'])
    evidence.recheck()
    return src, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=owned, required=True)
    p.add_argument('--corpus-sha256', required=True)
    p.add_argument('--output', type=owned, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU only')
    evidence = Evidence()
    src, results = run(a, evidence)
    code = {path: sha256(ROOT / path) for path in code_paths(__file__)}
    record = dict(kind='stage3_equant_pilot10_token_rate', status='completed', gpu_hours=0, seed=42,
                  city=src['city'], variant=src['variant'], data_fraction=.1, test_dispatch_allowed=False,
                  corpus_sha256=a.corpus_sha256, git_revision=revision(), source_code_sha256=code,
                  source_sha256=evidence.hashes, splits=results,
                  scope='Exact target sequence lengths on the same frozen supports; no trained VQ/FSQ quality or LLM output.',
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.touch(exist_ok=False)
    dump_json(a.output, record)


if __name__ == '__main__':
    main()
