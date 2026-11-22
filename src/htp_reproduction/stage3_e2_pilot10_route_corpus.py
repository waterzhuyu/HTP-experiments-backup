"""Create paired Qwen route SFT corpora for E2, without true interior inputs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage2_pilot10_task_corpus import write_split
from .stage2_text import assistant_prefix
from .stage3_e2_pilot10_content import FACTOR_SIZES
from .stage3_e2_pilot10_od_routes import CITIES, city_data
from .stage3_e5_pilot10_training import code_paths


KIND = 'stage3_e2_pilot10_qwen_route_corpus'
REPRESENTATIONS = ('raw', 'factors')
FACTOR_PREFIXES = ('length', 'bearing', 'incoming', 'outgoing')
OPEN = '<e2_route>'
CLOSE = '<e2_end>'
STATUS = 'route_only'
SHARD_ROWS = 1024


def road_token(road):
    return f'<e2_road_{road}>'


def factor_tokens(factor):
    return [f'<e2_{name}_{index}>' for name, index in zip(FACTOR_PREFIXES, factor, strict=True)]


def alphabet(representation, road_count):
    if representation == 'raw':
        symbols = [road_token(road) for road in range(road_count)]
    elif representation == 'factors':
        symbols = [f'<e2_{name}_{i}>' for name in FACTOR_PREFIXES for i in range(FACTOR_SIZES[name])]
    else:
        raise ValueError('Unknown E2 representation')
    return [OPEN, CLOSE, *symbols]


def public_prompt(city, origin, destination):
    return ('Generate a complete ordered road route from the public endpoints.\n'
            f'City: {city.capitalize()}\n'
            f'Origin road ID: {origin}\n'
            f'Destination road ID: {destination}\n'
            'Respond with the route in the trained representation.')


def route_answer(representation, route, factors):
    if representation == 'raw':
        content = (road_token(road) for road in route)
    elif representation == 'factors':
        content = (atom for road in route for atom in factor_tokens(factors[road]))
    else:
        raise ValueError('Unknown E2 representation')
    return OPEN + ''.join(content) + CLOSE


def make_tokenizer(representation, road_count):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    before = len(tokenizer)
    added = alphabet(representation, road_count)
    if tokenizer.add_special_tokens({'additional_special_tokens': added}) != len(added):
        raise ValueError('E2 requires a fresh Qwen base tokenizer')
    ids = tokenizer.convert_tokens_to_ids(added)
    if ids != list(range(before, before + len(added))):
        raise ValueError('E2 symbols must have contiguous ordered token IDs')
    if tokenizer.encode(''.join(added), add_special_tokens=False) != ids:
        raise ValueError('E2 symbols must be atomic in a contiguous answer')
    return tokenizer, dict(base_size=before, vocabulary_size=len(tokenizer), added_tokens=added,
                           added_ids=ids, added_token_count=len(added), eos_token_id=tokenizer.eos_token_id,
                           pad_token_id=tokenizer.pad_token_id)


def load_domains(city, info, a, e):
    full = {s: info[s] for s in SPLITS}
    if city != 'porto':
        return {city: full}
    e.check(a.regions / 'run.json', a.regions_sha256)
    r = e.record(a.regions / 'run.json')
    if (r.get('kind') != 'stage3_e2_pilot10_porto_d5_regions' or r.get('status') != 'completed'
            or r.get('city') != city or r.get('seed') != 42 or r.get('population_policy') != POLICY
            or r.get('test_dispatch_allowed') is not False
            or r['source_sha256'].get(str(a.porto_manifest / 'run.json')) != a.porto_sha256):
        raise ValueError('Exact passed Porto disjoint-region run required')
    region_file = 'road_region.npy'
    e.check(a.regions / region_file, r['output_sha256'][region_file])
    region = np.load(a.regions / region_file, allow_pickle=False)
    if region.shape != (len(info['factors']),) or not np.isin(region, [-1, 0, 1]).all():
        raise ValueError('Region labels must match canonical road index')
    domains = {city: full}
    for side, region_id in (('west', -1), ('east', 1)):
        domain = domains[f'porto_{side}'] = {}
        for split in SPLITS:
            name = f'{side}_{split}_ids.npy'
            e.check(a.regions / name, r['output_sha256'][name])
            ids = np.load(a.regions / name, allow_pickle=False)
            n = r['region_selections'][side]['train_matched' if split == 'train' else 'validation']
            if len(ids) != n or ids.dtype != np.int64 or not np.all(np.diff(ids) > 0):
                raise ValueError('Exact frozen canonical region trip selection required')
            domain[split] = {int(i): full[split][int(i)] for i in ids}
            if any(not np.all(region[path] == region_id) for path in domain[split].values()):
                raise ValueError('A selected path crossed the frozen Porto region boundary')
    return domains


def rows(city, representation, routes, factors):
    items = sorted(routes.items())
    for offset in range(0, len(items), SHARD_ROWS):
        yield [dict(traj_id=i, prompt=public_prompt(city, path[0], path[-1]),
                    answer=route_answer(representation, path, factors), match_status=STATUS)
               for i, path in items[offset:offset + SHARD_ROWS]]


def verify_pair(raw, factor, expected, stats):
    """Replay shard boundaries and identical packed prompt IDs without reading model weights."""
    left, right = raw['shards'], factor['shards']
    if len(left) != len(right):
        raise ValueError('Paired corpus has different shard coverage')
    count = paired_raw = paired_factors = 0
    digest = hashlib.sha256()
    fields = ['traj_id', 'prefix_tokens', 'target_tokens', 'input_ids']
    for a, b in zip(left, right, strict=True):
        x = pq.read_table(a['path'], columns=fields)
        y = pq.read_table(b['path'], columns=fields)
        for row, other in zip(x.to_pylist(), y.to_pylist(), strict=True):
            nx, ny = row['prefix_tokens'], other['prefix_tokens']
            i = row['traj_id']
            pre = row['input_ids'][:nx]
            if (i != other['traj_id'] or i != expected[count] or nx != ny
                    or pre != other['input_ids'][:ny]
                    or row['target_tokens'] != stats[i] + 3
                    or other['target_tokens'] != 4 * stats[i] + 3):
                raise ValueError('Paired prefix, canonical IDs or route token budget differ')
            digest.update(np.asarray([i, nx, *pre], dtype='<u8').tobytes())
            count += 1
            paired_raw += row['target_tokens']
            paired_factors += other['target_tokens']
    if count != len(expected):
        raise ValueError('Incomplete paired trip coverage')
    return dict(paired_rows=count, prefix_sha256=digest.hexdigest(),
                raw_supervised_tokens=paired_raw, factor_supervised_tokens=paired_factors)


def execute(a, out, r, e):
    base_files = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json')
    for name in base_files:
        e.check(BASE_MODEL / name)
    config = json.loads((BASE_MODEL / 'config.json').read_text())
    capacity = config['max_position_embeddings']
    r.update(domain_order=[], vocabularies={}, domains={}, base_model=str(BASE_MODEL), max_context=capacity)
    for city in CITIES:
        info = city_data(city, a, e)
        factors = info['factors']
        domains = load_domains(city, info, a, e)
        pairs = {}
        for representation in REPRESENTATIONS:
            tokenizer, vocabulary = make_tokenizer(representation, len(factors))
            folder = out / 'vocabularies' / city / representation
            tokenizer.save_pretrained(folder)
            dump_json(folder / 'vocabulary.json', vocabulary)
            # Neither representation is allowed to tokenize endpoints through its new answer symbols.
            prefix = assistant_prefix(public_prompt(city, 0, len(factors) - 1))
            if any(x >= vocabulary['base_size'] for x in tokenizer.encode(prefix, add_special_tokens=True)):
                raise ValueError('Public prompt unexpectedly used an added answer token')
            r['vocabularies'][f'{city}/{representation}'] = dict(
                path=str(folder), base_size=vocabulary['base_size'], added_count=vocabulary['added_token_count'],
                route_symbols=len(factors) if representation == 'raw' else sum(FACTOR_SIZES.values()),
                eos_token_id=vocabulary['eos_token_id'])
            pairs[representation] = tokenizer
        for domain, splits in domains.items():
            r['domain_order'].append(domain)
            current = r['domains'][domain] = dict(city=city, arms={}, pairing={})
            source = dict(ids={s: np.asarray(sorted(splits[s]), dtype=np.int64) for s in SPLITS},
                          counts={s: len(splits[s]) for s in SPLITS})
            for representation, tokenizer in pairs.items():
                arm = current['arms'][representation] = {}
                folder = out / domain / representation
                folder.mkdir(parents=True)
                for split in SPLITS:
                    def progress(state):
                        arm[split] = state
                        if state['samples'] % (8 * SHARD_ROWS) == 0 or state['status'] == 'completed':
                            dump_json(out / 'run.json', r)
                    write_split(rows(city, representation, splits[split], factors), source=source, split=split,
                                task='route_only', tokenizer=tokenizer, capacity=capacity, folder=folder / split,
                                progress=progress)
            for split in SPLITS:
                current['pairing'][split] = verify_pair(current['arms']['raw'][split],
                                                       current['arms']['factors'][split],
                                                       source['ids'][split],
                                                       {i: len(path) for i, path in splits[split].items()})
            dump_json(out / 'run.json', r)
    r.update(source_sha256=e.hashes, output_sha256={
        str(p.relative_to(out)): sha256(p) for p in out.rglob('*') if p.is_file() and p.name != 'run.json'})


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for city in CITIES:
        parser.add_argument(f'--{city}-manifest', type=Path, required=True)
        parser.add_argument(f'--{city}-sha256', required=True)
    parser.add_argument('--regions', type=Path, required=True)
    parser.add_argument('--regions-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('E2 route corpus creation is CPU only')
    for name in ('chengdu_manifest', 'porto_manifest', 'regions'):
        setattr(a, name, owned(getattr(a, name)))
    out = owned(a.output)
    ev = Evidence()
    sources = set(code_paths(__file__)) | {f'src/htp_reproduction/{name}.py' for name in (
        'stage2_task_corpus', 'stage2_pilot10_task_corpus', 'stage2_text', 'stage3_e2_pilot10_content',
        'stage3_e2_pilot10_od_routes', 'stage3_e2_pilot10_porto_regions')}
    code = {name: sha256(ROOT / name) for name in sorted(sources)}
    out.mkdir(parents=True, exist_ok=False)
    receipt = dict(kind=KIND, status='running', git_revision=revision(), source_code_sha256=code,
                   data_fraction=.1, seed=42, population_policy=POLICY, test_dispatch_allowed=False,
                   scope='Actual paired Qwen route-only corpora. No model forward, training, GPS or inference.',
                   conditioning='Same Qwen assistant prefix and public numeric OD sequence in both arms.',
                   supervision='Full canonical cpath, including endpoint roads, bracketed by two controls and EOS. '
                               'One raw or four factor symbols per occurrence. No truncation.',
                   budget='Matched trip IDs and optimizer schedule design. Raw/factor token counts differ.',
                   started_utc=utcnow(), command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', receipt)
    try:
        execute(a, out, receipt, ev)
        ev.recheck()
        if any(sha256(ROOT / n) != h for n, h in code.items()):
            raise ValueError('E2 source changed during corpus generation')
        receipt['status'] = 'completed'
    except BaseException:
        receipt.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        receipt['finished_utc'] = utcnow()
        dump_json(out / 'run.json', receipt)


if __name__ == '__main__':
    main()
