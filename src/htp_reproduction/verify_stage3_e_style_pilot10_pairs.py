"""Replay E-style paired TRAIN budgets and blind VAL prompts from exact source bytes."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from .stage2_task_corpus import original_route
from .stage2_text import assistant_prefix, shared_special_tokens
from .stage3_e_style_pilot10_probe import CODES, SEED
from . import stage3_e_style_pilot10_pairs as pairs
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e_style_pilot10_pair_verification'


def artifact(root, ledger, shard, evidence):
    path = owned(Path(shard['path']))
    digest = ledger[str(path.relative_to(root))]
    if digest != shard['sha256']:
        raise ValueError('Paired shard fingerprint differs from its inventory')
    evidence.check(path, digest)
    result = pq.read_table(path).to_pylist()
    if len(result) != shard['rows']:
        raise ValueError('Paired shard row count differs')
    return result


def lexical_setup(root, r, e):
    for path, digest in r['output_sha256'].items():
        if path.startswith('tokenizer/') or path == 'shared_vocabulary.json':
            e.check(root/path, digest)
    tokenizer = AutoTokenizer.from_pretrained(root/'tokenizer', local_files_only=True, trust_remote_code=False)
    vocab = e.record(root/'shared_vocabulary.json')
    symbols = shared_special_tokens(r['num_roads']) + pairs.added_symbols()
    ids = tokenizer.convert_tokens_to_ids(symbols)
    if (vocab['added_tokens'] != symbols or vocab['added_ids'] != ids or len(tokenizer) != vocab['vocabulary_size']
            or vocab['neutral_style_id'] != ids[-1-CODES] or vocab['style_ids'] != ids[-CODES:]):
        raise ValueError('Certified neutral and style IDs differ')
    return tokenizer, ids[-1-CODES], ids[-CODES:]


def verify_train(a, run, source, receipt, ids, codes, token_space, evidence):
    train = run['train']
    ledger = run['output_sha256']
    tokenizer, neutral_id, style_ids = token_space
    actual_files = train['arm_shards']
    original = pairs.chunks(a, source, receipt, 'train', ids, evidence)
    layout = hashlib.sha256()
    size = prefix_sum = target_sum = 0
    min_context, max_context = run['context_capacity'], 0
    for (_, block, original_rows), left, right in zip(
            original, actual_files['neutral'], actual_files['style'], strict=True):
        neutral = artifact(a.output, ledger, left, evidence)
        styled = artifact(a.output, ledger, right, evidence)
        all_prefixes = tokenizer([assistant_prefix(row['prompt']) for row in neutral+styled],
                                 add_special_tokens=True, truncation=False)['input_ids']
        n = len(neutral)
        for src, m, s, m_ids, s_ids, code in zip(original_rows, neutral, styled, all_prefixes[:n],
                                                  all_prefixes[n:], codes[block], strict=True):
            route = original_route(src['prompt'], run['num_roads'])
            conditions = [pairs.route_prompt(route, run['city'], run['num_roads'], sym)
                          for sym in (pairs.NULL_STYLE, pairs.style_symbol(code))]
            target = src['input_ids'][src['prefix_tokens']:]
            pre = len(m_ids)
            pos, = [i for i,(i1,i2) in enumerate(zip(m_ids, s_ids, strict=True)) if i1 != i2]
            if ([m['prompt'], s['prompt']] != conditions or m_ids[pos] != neutral_id
                    or s_ids[pos] != style_ids[code] or target[-1] != tokenizer.eos_token_id):
                raise ValueError('Training route-only/correct TRAIN-style prompt differs')
            for row, pids in ((m, m_ids), (s, s_ids)):
                if (row['traj_id'] != src['traj_id'] or row['answer'] != src['answer']
                        or row['match_status'] != 'full_native' or row['prefix_tokens'] != pre
                        or row['target_tokens'] != len(target) or row['input_ids'] != pids+target):
                    raise ValueError('Paired answer tokens or supervision boundary differ')
            layout.update(np.asarray([src['traj_id'], pre, pos, len(target)], dtype='<u8').tobytes())
            layout.update(np.asarray(target, dtype='<u4').tobytes())
            size += 1
            prefix_sum += pre
            target_sum += len(target)
            min_context = min(min_context, pre+len(target))
            max_context = max(max_context, pre+len(target))
    check = dict(rows=size, per_arm_context_tokens=prefix_sum+target_sum, per_arm_target_tokens=target_sum,
                 paired_layout_and_answer_sha256=layout.hexdigest(), min_context=min_context, max_context=max_context)
    pairs.require(train, check)
    return check


def verify_validation(a, run, source, receipt, ids, counts, token_space, evidence):
    tokenizer, neutral_id, style_ids = token_space
    histogram = np.zeros(CODES, dtype=np.int64)
    all_seeds = set()
    size = 0
    original = pairs.chunks(a, source, receipt, 'validation', ids, evidence)
    for (_, _, source_rows), ref in zip(original, run['validation']['shards'], strict=True):
        rows = artifact(a.output, run['output_sha256'], ref, evidence)
        routes = [original_route(r['prompt'], run['num_roads']) for r in source_rows]
        prompts = [pairs.route_prompt(route, run['city'], run['num_roads'], pairs.NULL_STYLE) for route in routes]
        prefixes = tokenizer([assistant_prefix(p) for p in prompts], add_special_tokens=True,
                             truncation=False)['input_ids']
        for row, route, prefix, original_row in zip(rows, routes, prefixes, source_rows, strict=True):
            if set(row) != set(pairs.VAL_FIELDS.names):
                raise ValueError('Blind validation field inventory differs')
            expected_codes, expected_seeds = pairs.allocation(run['city'], original_row['traj_id'], counts / counts.sum())
            position = row['style_token_position']
            if (row['traj_id'] != original_row['traj_id'] or row['given_route'] != route
                    or row['neutral_input_ids'] != prefix or prefix.count(neutral_id) != 1
                    or prefix.index(neutral_id) != position or len(prefix) >= run['context_capacity']
                    or row['replicate_style_codes'] != expected_codes or row['replicate_seeds'] != expected_seeds
                    or len(set(expected_codes)) != pairs.REPLICATES):
                raise ValueError('Blind VAL route, prompts, style codes or paired RNG differ')
            styled = [assistant_prefix(pairs.route_prompt(route, run['city'], run['num_roads'], pairs.style_symbol(code)))
                      for code in expected_codes]
            enc = tokenizer(styled, add_special_tokens=True, truncation=False)['input_ids']
            for code, actual in zip(expected_codes, enc, strict=True):
                desired = prefix.copy()
                desired[position] = style_ids[code]
                if desired != actual:
                    raise ValueError('VAL style swap differs from lexical one-token intervention')
            all_seeds.update(expected_seeds)
            histogram[expected_codes] += 1
            size += 1
    expected = size*pairs.REPLICATES
    if size != len(ids) or len(all_seeds) != expected:
        raise ValueError('Blind VAL population or per-request sampling seed is duplicated/incomplete')
    check = dict(routes=size, replicates_per_route=pairs.REPLICATES, requests_per_arm=expected,
                 code_draw_counts=histogram.tolist())
    pairs.require(run['validation'], check)
    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', type=Path, required=True)
    p.add_argument('--pair-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Verification requires empty CUDA visibility')
    path, output = owned(args.pair), owned(args.output)
    if output.exists():
        raise FileExistsError(output)
    e = Evidence()
    git = revision()
    run = pairs.checked_record(path/'run.json', args.pair_sha256, e)
    pairs.require(run, dict(kind=pairs.KIND, status='completed', phase='completed', seed=SEED,
                            population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False))
    verify_code(run, e, sources=sorted(set(code_paths(pairs.__file__)) | {'third_party/htp/stage4_evaluation.py'}))
    a = SimpleNamespace(city=run['city'], variant=run['variant'], source=owned(Path(run['source_corpus'])),
                        verification=owned(Path(run['source_verification'])),
                        verification_sha256=run['source_verification_sha256'],
                        probe=owned(Path(run['style_probe'])), probe_sha256=run['style_probe_sha256'], output=path)
    source, receipt, probe, ids, codes = pairs.load_sources(a, e)
    if run['endpoint_leakage_gate_passed'] != probe['endpoint_gate_passed']:
        raise ValueError('Paired run omitted the endpoint leakage result')
    for name in source['output_sha256']:
        if name.startswith('tokenizer/') or name == 'shared_vocabulary.json':
            pairs.source_file(a, source, receipt, e, name)
    token_space = lexical_setup(path, run, e)
    train = verify_train(a, run, source, receipt, ids['train'], codes, token_space, e)
    val = verify_validation(a, run, source, receipt, ids['validation'], np.bincount(codes, minlength=CODES),
                            token_space, e)
    for name, digest in run['source_sha256'].items():
        if e.hashes.get(name) != digest:
            raise ValueError('Source dependency did not replay: ' + name)
    if any(name.endswith('/validation_codes.npz') for name in e.hashes):
        raise ValueError('Blind validation may not access observed VAL style')
    e.recheck()
    hashes = {p: sha256(ROOT/p) for p in code_paths(__file__)}
    dump_json(output, dict(kind=KIND, status='passed', checked_run=str(path), checked_run_sha256=args.pair_sha256,
                           city=run['city'], variant=run['variant'], seed=SEED, git_revision=git,
                           device='cpu', gpu_hours=0, test_dispatch_allowed=False, source_sha256=e.hashes.copy(),
                           source_code_sha256=hashes, train=train, validation=val,
                           command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                           verified_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
