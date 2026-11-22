"""Build route-only, length-matched E-style training arms and blind VAL requests."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_task_corpus import original_route, tokenize_rows, write_shard
from .stage2_text import assistant_prefix, road_sequence, shared_special_tokens
from .stage3_e_style_pilot10_probe import CODES, SEED
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e_style_pilot10_paired_corpus'
ARMS = ('neutral', 'style')
VARIANTS = ('E3-a', 'E3-b', 'E3-c')
REPLICATES = 4
NULL_STYLE = '<st_neutral>'
CADENCE = {'chengdu': 10, 'porto': 15}
VAL_FIELDS = pa.schema([
    ('traj_id', pa.int64()),
    ('given_route', pa.list_(pa.int32())),
    ('neutral_input_ids', pa.list_(pa.int32())),
    ('style_token_position', pa.int32()),
    ('replicate_style_codes', pa.list_(pa.int8(), REPLICATES)),
    ('replicate_seeds', pa.list_(pa.int64(), REPLICATES)),
])


def style_symbol(code):
    return f'<st_{code}>'


def added_symbols():
    return [NULL_STYLE, *(style_symbol(i) for i in range(CODES))]


def route_prompt(route, city, num_roads, symbol):
    return (f'Generate trajectory tokens for this road sequence: {road_sequence(route, num_roads)}.\n'
            f'Target GPS sampling interval: {CADENCE[city]} seconds.\n'
            f'Global motion style: {symbol}')


def allocation(city, traj_id, probabilities):
    key = f'stage3-e-style-v1|{SEED}|{city}|{traj_id}|'
    def hash_seed(suffix):
        return int.from_bytes(hashlib.sha256((key + suffix).encode()).digest()[:8], 'little') >> 1
    rng = np.random.default_rng(hash_seed('style-codes'))
    codes = rng.choice(CODES, size=REPLICATES, p=probabilities, replace=False)
    seeds = [hash_seed(f'generation-{i}') for i in range(REPLICATES)]
    return codes.tolist(), seeds


def checked_record(path, digest, evidence):
    record = evidence.record(path)
    if evidence.hashes[str(path.resolve())] != digest:
        raise ValueError('Expected exact source record: ' + str(path))
    return record


def require(record, expected):
    for name, value in expected.items():
        if record.get(name) != value:
            raise ValueError(f'Source field {name} differs from required {value!r}')


def canonical_ids(manifest, split, evidence):
    path = manifest / f'{split}_traj_ids.npy'
    if str(path) not in evidence.hashes:
        raise ValueError('Missing embedded source ID fingerprint')
    ids = np.load(path, allow_pickle=False)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) == 0
            or np.any(ids < 0) or np.any(np.diff(ids) <= 0)):
        raise ValueError('Sorted unique canonical trip IDs required')
    return ids


def load_sources(a, evidence):
    receipt = checked_record(a.verification, a.verification_sha256, evidence)
    expected = dict(city=a.city, variant=a.variant, task='given_route', seed=SEED,
                    population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False)
    require(receipt, dict(expected, kind='stage2_pilot10_task_terminal_verification', status='passed',
                          corpus=str(a.source)))
    source = checked_record(a.source/'run.json', receipt['source_run_sha256'], evidence)
    require(source, dict(expected, kind='stage2_pilot10_task_corpus', status='completed', view='full_native'))
    probe = checked_record(a.probe/'run.json', a.probe_sha256, evidence)
    require(probe, dict(kind='stage3_e_style_pilot10_endpoint_probe', status='completed',
                        city=a.city, seed=SEED, policy=POLICY, data_fraction=.1, style_codes=CODES,
                        test_dispatch_allowed=False, population_manifest=source['population_manifest']))
    manifest = owned(Path(source['population_manifest']))
    manifest_path = manifest / 'run.json'
    policy = checked_record(manifest_path, probe['source_sha256'][str(manifest_path)], evidence)
    require(policy, dict(kind='stage234_pilot10_population', status='completed', city=a.city,
                         policy=POLICY, seed=SEED, fraction=.1, test_dispatch_allowed=False))
    ids = {}
    for split in ('train', 'validation'):
        ids_path = manifest / f'{split}_traj_ids.npy'
        evidence.check(ids_path, policy['output_sha256'][ids_path.name])
        ids[split] = canonical_ids(manifest, split, evidence)
        if len(ids[split]) != source['counts'][split]:
            raise ValueError('Canonical trip population differs from source counts')
    path = a.probe / 'train_codes.npz'
    evidence.check(path, probe['output_sha256'][path.name])
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data['traj_ids'], ids['train']) or data['supported'].shape != ids['train'].shape:
            raise ValueError('TRAIN style trip identity or coverage differs')
        codes = data['style_codes']
    if (codes.dtype.kind not in 'iu' or codes.shape != ids['train'].shape
            or np.any(codes < 0) or np.any(codes >= CODES)):
        raise ValueError('Invalid frozen TRAIN code')
    counts = np.bincount(codes, minlength=CODES)
    if np.count_nonzero(counts) < REPLICATES or counts.tolist() != probe['train']['code_counts']:
        raise ValueError('TRAIN style distribution differs from certified counts')
    # No validation_codes.npz read or hash, even if it exists.
    return source, receipt, probe, ids, codes


def source_file(a, source, receipt, evidence, name):
    path = (a.source / name).resolve()
    name = str(path.relative_to(a.source))
    digest = source['output_sha256'][name]
    if receipt['verified_artifact_sha256'].get(str(path)) != digest:
        raise ValueError('File outside independently verified task corpus')
    evidence.check(path, digest)
    return path


def make_tokenizer(a, source, receipt, evidence):
    for name in source['output_sha256']:
        if name.startswith('tokenizer/') or name == 'shared_vocabulary.json':
            source_file(a, source, receipt, evidence, name)
    vocabulary = evidence.record(a.source / 'shared_vocabulary.json')
    tokenizer = AutoTokenizer.from_pretrained(a.source/'tokenizer', local_files_only=True, trust_remote_code=False)
    base_symbols = shared_special_tokens(source['num_roads'])
    before = len(tokenizer)
    if (vocabulary['added_tokens'] != base_symbols or vocabulary['vocabulary_size'] != before
            or vocabulary['added_ids'] != tokenizer.convert_tokens_to_ids(base_symbols)
            or tokenizer.eos_token_id != 151645):
        raise ValueError('Exact base E3 atomic vocabulary required')
    symbols = added_symbols()
    new_count = tokenizer.add_special_tokens({'additional_special_tokens': symbols},
                                             replace_additional_special_tokens=False)
    new_ids = tokenizer.convert_tokens_to_ids(symbols)
    if (new_count != len(symbols) or new_ids != list(range(before, before+len(symbols)))
            or tokenizer.encode(''.join(symbols), add_special_tokens=False) != new_ids):
        raise ValueError('Style symbols must be disjoint contiguous atomic additions')
    tokenizer.save_pretrained(a.output/'tokenizer')
    vocabulary.update(added_tokens=base_symbols+symbols, added_ids=vocabulary['added_ids']+new_ids,
                      last_added_id=new_ids[-1], vocabulary_size=len(tokenizer),
                      added_token_count=len(base_symbols)+len(symbols), neutral_style_id=new_ids[0],
                      style_ids=new_ids[1:])
    dump_json(a.output/'shared_vocabulary.json', vocabulary)
    return tokenizer, new_ids[0], new_ids[1:]


def chunks(a, source, receipt, split, ids, evidence):
    columns = ['traj_id', 'prompt', 'answer', 'input_ids', 'prefix_tokens', 'match_status'] if split == 'train' else [
        'traj_id', 'prompt']
    cursor = 0
    for shard in source['splits'][split]['shards']:
        path = source_file(a, source, receipt, evidence, Path(shard['path']).relative_to(a.source))
        if evidence.hashes[str(path)] != shard['sha256']:
            raise ValueError('Source shard content does not match its manifest')
        rows = pq.read_table(path, columns=columns).to_pylist()
        end = cursor + len(rows)
        if len(rows) != shard['rows'] or [r['traj_id'] for r in rows] != ids[cursor:end].tolist():
            raise ValueError('Shard order or trip identity differs')
        yield path.name, slice(cursor, end), rows
        cursor = end
    if cursor != len(ids):
        raise ValueError('Incomplete source split')


def check_prefix(neutral_ids, style_ids, neutral_id, style_id):
    if neutral_ids.count(neutral_id) != 1:
        raise ValueError('A single neutral style placeholder is required')
    position = neutral_ids.index(neutral_id)
    changed = neutral_ids.copy()
    changed[position] = style_id
    if changed != style_ids:
        raise ValueError('Paired prompts may differ at exactly one position')
    return position


def train_pairs(a, source, receipt, ids, codes, evidence, tokenizer, neutral_id, style_ids):
    shard_lists = {arm: [] for arm in ARMS}
    for arm in ARMS:
        (a.output/arm/'train').mkdir(parents=True, exist_ok=False)
    layout = hashlib.sha256()
    context_tokens = target_tokens = 0
    min_width, max_width = source['context_capacity'], 0
    for name, index, rows in chunks(a, source, receipt, 'train', ids, evidence):
        routes = [original_route(r['prompt'], source['num_roads']) for r in rows]
        clean = [{k: r[k] for k in ('traj_id', 'answer', 'match_status')} for r in rows]
        neutral = [dict(r, prompt=route_prompt(route, a.city, source['num_roads'], NULL_STYLE))
                   for r, route in zip(clean, routes, strict=True)]
        arm_rows = tokenize_rows(tokenizer, neutral, max_context=source['context_capacity'])
        styled = [route_prompt(route, a.city, source['num_roads'], style_symbol(code))
                  for route, code in zip(routes, codes[index], strict=True)]
        styled_ids = tokenizer([assistant_prefix(p) for p in styled], add_special_tokens=True,
                               truncation=False)['input_ids']
        styled_rows = []
        for old, row, prompt, prefix, code in zip(rows, arm_rows, styled, styled_ids, codes[index], strict=True):
            start = row['prefix_tokens']
            target = row['input_ids'][start:]
            if target != old['input_ids'][old['prefix_tokens']:] or row['match_status'] != 'full_native':
                raise ValueError('Original E3 answer, EOS and support must remain byte-identical in token space')
            position = check_prefix(row['input_ids'][:start], prefix, neutral_id, style_ids[code])
            styled_rows.append(dict(row, prompt=prompt, input_ids=prefix+target))
            layout.update(np.asarray([row['traj_id'], start, position, len(target)], dtype='<u8').tobytes())
            layout.update(np.asarray(target, dtype='<u4').tobytes())
            context_tokens += len(row['input_ids'])
            target_tokens += len(target)
            min_width = min(min_width, len(row['input_ids']))
            max_width = max(max_width, len(row['input_ids']))
        for arm, entries in zip(ARMS, (arm_rows, styled_rows), strict=True):
            shard_lists[arm].append(write_shard(a.output/arm/'train'/name, entries))
    return dict(rows=len(ids), arm_shards=shard_lists, per_arm_context_tokens=context_tokens,
                per_arm_target_tokens=target_tokens, paired_layout_and_answer_sha256=layout.hexdigest(),
                min_context=min_width, max_context=max_width)


def validation_requests(a, source, receipt, ids, counts, evidence, tokenizer, neutral_id, style_ids):
    out = a.output/'validation_requests'
    out.mkdir()
    params = counts / counts.sum()
    histogram = np.zeros(CODES, dtype=np.int64)
    outputs = []
    for name, _, rows in chunks(a, source, receipt, 'validation', ids, evidence):
        requests = []
        routes = [original_route(r['prompt'], source['num_roads']) for r in rows]
        neutral = [assistant_prefix(route_prompt(route, a.city, source['num_roads'], NULL_STYLE))
                   for route in routes]
        neutral_prefixes = tokenizer(neutral, add_special_tokens=True, truncation=False)['input_ids']
        allocated = [allocation(a.city, r['traj_id'], params) for r in rows]
        styled = [assistant_prefix(route_prompt(route, a.city, source['num_roads'], style_symbol(code)))
                  for route, (codes, _) in zip(routes, allocated, strict=True) for code in codes]
        style_prefixes = iter(tokenizer(styled, add_special_tokens=True, truncation=False)['input_ids'])
        for row, route, baseline, (codes, seeds) in zip(rows, routes, neutral_prefixes, allocated, strict=True):
            if len(baseline) >= source['context_capacity']:
                raise ValueError('Validation route prompt has no generation token space')
            for code in codes:
                position = check_prefix(baseline, next(style_prefixes), neutral_id, style_ids[code])
                histogram[code] += 1
            requests.append(dict(traj_id=row['traj_id'], given_route=route, neutral_input_ids=baseline,
                                 style_token_position=position, replicate_style_codes=codes, replicate_seeds=seeds))
        path = out/name
        pq.write_table(pa.Table.from_pylist(requests, schema=VAL_FIELDS), path, compression='zstd')
        outputs.append(dict(path=str(path), rows=len(requests), sha256=sha256(path)))
    return dict(routes=len(ids), replicates_per_route=REPLICATES, requests_per_arm=len(ids)*REPLICATES,
                code_draw_counts=histogram.tolist(), shards=outputs)


def execute(a, report):
    evidence = Evidence()
    source, receipt, probe, ids, codes = load_sources(a, evidence)
    tokenizer, neutral_id, style_ids = make_tokenizer(a, source, receipt, evidence)
    counts = np.bincount(codes, minlength=CODES)
    report.update(phase='build_paired_train', num_roads=source['num_roads'], context_capacity=source['context_capacity'],
                  population_manifest=source['population_manifest'], model_provenance=source['model_provenance'],
                  endpoint_leakage_gate_passed=probe['endpoint_gate_passed'],
                  fixed_train_style_distribution=counts.tolist())
    dump_json(a.output/'run.json', report)
    report['train'] = train_pairs(a, source, receipt, ids['train'], codes, evidence, tokenizer, neutral_id, style_ids)
    report['phase'] = 'build_blind_validation_requests'
    dump_json(a.output/'run.json', report)
    report['validation'] = validation_requests(a, source, receipt, ids['validation'], counts, evidence,
                                               tokenizer, neutral_id, style_ids)
    evidence.recheck()
    report.update(source_sha256=evidence.hashes.copy(), output_sha256={
        str(p.relative_to(a.output)): sha256(p) for p in sorted(a.output.rglob('*'))
        if p.is_file() and p.name != 'run.json'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CADENCE, required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    for arg in ('source', 'verification', 'probe', 'output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    for arg in ('verification-sha256', 'probe-sha256'):
        parser.add_argument('--'+arg, required=True)
    a = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Style corpus construction requires empty CUDA visibility')
    for arg in ('source', 'verification', 'probe', 'output'):
        setattr(a, arg, owned(getattr(a, arg)))
    commit = revision()
    code = set(code_paths(__file__)) | {'third_party/htp/stage4_evaluation.py'}
    hashes = {p: sha256(ROOT/p) for p in sorted(code)}
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(kind=KIND, status='running', phase='bind_sources', city=a.city, variant=a.variant,
                  task='given_route', seed=SEED, population_policy=POLICY, data_fraction=.1, device='cpu',
                  gpu_hours=0, arms=ARMS, git_revision=commit, source_code_sha256=hashes,
                  source_corpus=str(a.source), source_verification=str(a.verification),
                  source_verification_sha256=a.verification_sha256, style_probe=str(a.probe),
                  style_probe_sha256=a.probe_sha256, test_dispatch_allowed=False, full_dispatch_allowed=False,
                  route_condition='Ordered road IDs and fixed city cadence only; original realized time, length and start discarded',
                  validation_condition='No answer or observed VAL motion style; four distinct TRAIN frequency-weighted draws per route',
                  seed_policy='Domain-separated SHA256 per city and trip; same generation seed per replicate in both arms',
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json', report)
    try:
        execute(a, report)
        if any(sha256(ROOT/p) != digest for p, digest in hashes.items()):
            raise ValueError('Source changed during corpus generation')
        report.update(status='completed', phase='completed')
    except BaseException:
        report.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        report.update(ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        dump_json(a.output/'run.json', report)


if __name__ == '__main__':
    main()
