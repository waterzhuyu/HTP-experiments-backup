"""Construct matched, length-controlled historic POI prompts for Porto E3-c."""
import argparse
from collections import Counter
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
from .stage2_codec import parse_segments
from .stage2_pilot10_model_source import owned
from .stage2_task_corpus import original_route, summarize_lengths, tokenize_rows, write_shard
from .stage2_text import FAILURE_INPUT, assistant_prefix, shared_special_tokens
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_u_corpus import write_unsupported


KIND = 'stage3_porto_e_poi_pilot10_paired_corpus'
CONFIG = ROOT / 'configs/stage3_porto_e_poi_pair.json'
TASKS = ('given_route', 'next_road')
ARMS = ('masked', 'poi')
FIELDS = ('total', 'amenity', 'shop', 'tourism', 'leisure')
CUTS = (1, 2, 4, 8, 16)
NEXT_PREFIX = 'Predict the next road after the observed trajectory prefix.\nObserved trajectory: '
NEXT_SUFFIX = '\nOutput one road token.'
FEATURE_LABEL = '\nHistoric POI counts within 500 m for each observed road in sequence (total, amenity, shop, tourism, leisure):\n'


def tag(field, value):
    return f'<poi_{field}_{value}>'


def added_symbols():
    return [tag(f, v) for f in FIELDS for v in (*range(len(CUTS) + 1), 'mask')]


def observed_roads(task, prompt, count):
    if task == 'given_route':
        return original_route(prompt, count)
    if task != 'next_road' or not prompt.startswith(NEXT_PREFIX) or not prompt.endswith(NEXT_SUFFIX):
        raise ValueError('Expected certified E3-c prefix-only next-road task')
    observed = prompt[len(NEXT_PREFIX):-len(NEXT_SUFFIX)]
    if observed == FAILURE_INPUT:
        return []
    segments = parse_segments(observed, variant='E3-c', num_roads=count)
    return [road for segment in segments for road in segment.roads]


def features(road, bins, arm):
    if arm not in ARMS:
        raise ValueError('Expected POI or masked control')
    values = bins[road].tolist() if arm == 'poi' else ['mask'] * len(FIELDS)
    return ''.join(tag(f, v) for f, v in zip(FIELDS, values, strict=True))


def augmented(prompt, road_ids, bins, arm):
    return prompt + FEATURE_LABEL + (''.join(features(r, bins, arm) for r in road_ids)
                                     if road_ids else 'Unavailable for this observed prefix.')


def bound_read(path, digest, e):
    e.check(path, digest)
    return e.record(path)


def freeze_registry(e):
    config = e.record(CONFIG)
    if (tuple(config['tasks']) != TASKS or tuple(config['arms']) != ARMS or tuple(config['fields']) != FIELDS
            or tuple(config['count_bin_lower_bounds']) != CUTS or config['radius_m'] != 500
            or config['seed'] != 42 or config['variant'] != 'E3-c' or config['city'] != 'porto'
            or config['test_dispatch_allowed'] is not False):
        raise ValueError('POI corpus does not match the frozen protocol')
    return config


def certified_source(folder, terminal, terminal_sha, task, e):
    receipt = bound_read(terminal, terminal_sha, e)
    kind, check_kind, ref = {
        'given_route': ('stage2_pilot10_task_corpus', 'stage2_pilot10_task_terminal_verification', 'corpus'),
        'next_road': ('stage4_pilot10_understanding_corpora', 'stage4_pilot10_understanding_corpora_verification', 'source_run'),
    }[task]
    source = bound_read(folder / 'run.json', receipt['source_run_sha256'], e)
    shared = dict(city='porto', variant='E3-c', seed=42)
    if (any(source.get(k) != v or receipt.get(k) != v for k, v in shared.items())
            or source.get('kind') != kind or source.get('status') != 'completed'
            or source.get('population_policy') != POLICY or source.get('test_dispatch_allowed') is not False
            or receipt.get('kind') != check_kind or receipt.get('status') != 'passed'
            or receipt.get(ref) != str(folder) or (task == 'given_route' and source.get('task') != task)):
        raise ValueError('Independently verified Porto E3-c source task required')
    return source


def load_count_bins(folder, digest, given, e):
    record = bound_read(folder / 'run.json', digest, e)
    required = dict(kind='stage3_porto_pilot10_e_poi_coverage', status='completed', city='porto',
                    seed=42, radius_m=500, test_dispatch_allowed=False)
    if any(record.get(k) != v for k, v in required.items()):
        raise ValueError('Completed Porto historical 500 m POI audit required')
    data = folder / 'road_poi_counts.npz'
    e.check(data, record['output_sha256'][data.name])
    keys = record['category_order']
    if len(set(keys)) != len(keys) or not all(f in keys for f in FIELDS[1:]):
        raise ValueError('Unexpected category order in the historical archive')
    map_files = {n: h for n, h in record['source_sha256'].items() if n.endswith('/rn/edge_info.csv')}
    if len(map_files) != 1:
        raise ValueError('Expected a single historical-feature road inventory')
    road_file, road_sha = next(iter(map_files.items()))
    prepared_run, = [Path(n) for n in given['source_sha256'] if n.endswith('/data_v2/porto/run.json')]
    prep = bound_read(prepared_run, given['source_sha256'][str(prepared_run)], e)
    if prep['source_sha256']['rn/edge_info.csv'] != road_sha:
        raise ValueError('Historical labels use a different E3-c road index')
    e.check(road_file, road_sha)
    with np.load(data, allow_pickle=False) as array:
        # TRAIN traffic counts in this file do not enter either prompt.
        total, fine = array['total'], array['counts_by_key']
    n = given['num_roads']
    if (total.shape != (n,) or fine.shape != (n, len(keys)) or total.dtype.kind not in 'iu'
            or fine.dtype.kind not in 'iu' or np.any(total < 0) or np.any(fine < 0)
            or np.any(fine > total[:, None])):
        raise ValueError('Historical road POI counts have invalid shape or units')
    counts = np.column_stack([total, *[fine[:, keys.index(k)] for k in FIELDS[1:]]])
    bins = np.searchsorted(CUTS, counts, side='right')
    return bins, {k: record[k] for k in ('source_public', 'earliest_selected_train_start_utc', 'metrics')}


def get_tokenizer(given_dir, given, e, out):
    folder = given_dir / 'tokenizer'
    for name, digest in given['output_sha256'].items():
        if name.startswith('tokenizer/') or name == 'shared_vocabulary.json':
            e.check(given_dir / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    v = e.record(given_dir / 'shared_vocabulary.json')
    before = len(tokenizer)
    if (v['vocabulary_size'] != before or v['added_tokens'] != shared_special_tokens(given['num_roads'])
            or tokenizer.convert_tokens_to_ids(v['added_tokens']) != v['added_ids'] or tokenizer.eos_token_id != 151645):
        raise ValueError('POI controls require the same verified E3-c Qwen vocabulary')
    new = added_symbols()
    if tokenizer.add_special_tokens({'additional_special_tokens': new},
                                    replace_additional_special_tokens=False) != len(new):
        raise ValueError('POI atomic symbol collision')
    new_ids = list(range(before, before+len(new)))
    if tokenizer.encode(''.join(new), add_special_tokens=False) != new_ids:
        raise ValueError('Contiguous POI tokens must preserve one atom per field')
    mask_by_symbol = {tokenizer.convert_tokens_to_ids(tag(f, k)): tokenizer.convert_tokens_to_ids(tag(f, 'mask'))
                      for f in FIELDS for k in range(len(CUTS) + 1)}
    tokenizer.save_pretrained(out / 'tokenizer')
    vocab = dict(v, vocabulary_size=len(tokenizer), added_token_count=len(v['added_ids'])+len(new),
                 added_tokens=v['added_tokens']+new, added_ids=v['added_ids']+new_ids,
                 poi_symbols=new, poi_ids=new_ids, unmodified_e3_vocabulary_size=before)
    dump_json(out / 'shared_vocabulary.json', vocab)
    return tokenizer, mask_by_symbol


def bound_shards(folder, source, records, e):
    for record in records:
        path = Path(record['path']).resolve()
        relative = str(path.relative_to(folder))
        if source['output_sha256'][relative] != record['sha256']:
            raise ValueError('Corrupted authenticated source shard')
        e.check(path, record['sha256'])
        data = pq.read_table(path).to_pylist()
        if len(data) != record['rows']:
            raise ValueError('E-POI source shard row count differs')
        yield path.name, data


def paired_prefix(masked, poi, lut):
    if len(masked) != len(poi):
        raise ValueError('POI arms must share actual prefix lengths')
    changed = 0
    for i, j in zip(masked, poi, strict=True):
        if i != j:
            if lut.get(j) != i:
                raise ValueError('Pair abruptly changed a non-POI token or the field order')
            changed += 1
    return changed


def write_role(task, split, source, folder, full_ids, tokenizer, lut, bins, out, e):
    counts = Counter()
    ledger, unique = hashlib.sha256(), set()
    dest = {arm: out / task / arm / split for arm in ARMS}
    states = {arm: dict(shards=[], unsupported_shards=[]) for arm in ARMS}
    for path in dest.values():
        path.mkdir(parents=True, exist_ok=False)
    lengths = {'prefix': [], 'target': [], 'context': []}
    for support in ('shards', 'unsupported_shards'):
        for name, source_rows in bound_shards(folder, source, source['splits'][split].get(task, source['splits'][split]).get(support, ()), e):
            raw = {arm: [] for arm in ARMS}
            support_counts = []
            for r in source_rows:
                i = r['traj_id']
                if i in unique:
                    raise ValueError('Duplicate requested trip in supported and unsupported cohorts')
                unique.add(i)
                road_ids = observed_roads(task, r['prompt'], len(bins))
                n = len(road_ids)
                counts['observed_road_occurrences'] += n
                counts['poiless_prefix_rows'] += int(n == 0)
                counts['positive_historical_poi_rows'] += int(n > 0 and np.any(bins[road_ids, 0] > 0))
                support_counts.append(n * len(FIELDS))
                for arm in ARMS:
                    row = {k: r[k] for k in ('traj_id', 'match_status')}
                    row['prompt'] = augmented(r['prompt'], road_ids, bins, arm)
                    key = 'answer' if support == 'shards' else 'reason'
                    row[key] = r[key]
                    raw[arm].append(row)
            if support == 'shards':
                examples = {arm: tokenize_rows(tokenizer, raw[arm], max_context=source['context_capacity']) for arm in ARMS}
                for old, m, p, expected in zip(source_rows, examples['masked'], examples['poi'], support_counts, strict=True):
                    n = m['prefix_tokens']
                    old_suffix = old['input_ids'][old['prefix_tokens']:]
                    target = m['input_ids'][n:]
                    if (n != p['prefix_tokens'] or old_suffix != target or target != p['input_ids'][n:]
                            or len(target) != old['target_tokens']
                            or (task == 'next_road' and len(target) != 2)):
                        raise ValueError('Source and paired answer token IDs must be identical')
                    if paired_prefix(m['input_ids'][:n], p['input_ids'][:n], lut) != expected:
                        raise ValueError('Unexpected number of paired POI positions')
                    ledger.update(np.asarray([old['traj_id'], n, len(target)], dtype='<u8').tobytes())
                    ledger.update(np.asarray(target, dtype='<u4').tobytes())
                    for key, value in zip(lengths, (n, len(target), n+len(target)), strict=True):
                        lengths[key].append(value)
                counts['eligible'] += len(source_rows)
                for arm in ARMS:
                    states[arm][support].append(write_shard(dest[arm] / name, examples[arm]))
            else:
                for arm in ARMS:
                    states[arm][support].append(write_unsupported(dest[arm] / name, raw[arm], tokenizer, source['context_capacity']))
                prefixes = [tokenizer([assistant_prefix(row['prompt']) for row in raw[arm]],
                                      add_special_tokens=True)['input_ids'] for arm in ARMS]
                for r, m, p, n in zip(source_rows, *prefixes, support_counts, strict=True):
                    if paired_prefix(m, p, lut) != n:
                        raise ValueError('Unsupported pair changed a non-POI token')
                    ledger.update(np.asarray([r['traj_id'], len(m), 0], dtype='<u8').tobytes())
                counts['unsupported'] += len(source_rows)
    if sorted(unique) != full_ids.tolist() or not lengths['target']:
        raise ValueError('Porto selected TRAIN/VAL is incomplete')
    summary = dict(counts, requested=len(unique), per_arm_total_supervised_tokens=sum(lengths['target']),
                   paired_layout_and_answer_sha256=ledger.hexdigest(), token_lengths={
                       n: summarize_lengths(x) for n, x in lengths.items()})
    return dict(summary=summary, arms=states)


def execute(a, out, r, e):
    config = freeze_registry(e)
    sources = {t: certified_source(getattr(a, t), getattr(a, t+'_terminal'), getattr(a, t+'_terminal_sha256'), t, e)
               for t in TASKS}
    given = sources['given_route']
    u = sources['next_road']
    pop = owned(Path(given['population_manifest']))
    if (u['population_manifest'] != str(pop) or u['counts'] != given['counts'] or u['num_roads'] != given['num_roads']
            or u['context_capacity'] != given['context_capacity'] or
            given['counts'] != dict(train=51377, validation=2422)):
        raise ValueError('Exact matched Porto corpus population and Qwen vocabulary required')
    bins, provenance = load_count_bins(a.poi_audit, a.poi_sha256, given, e)
    tokenizer, lut = get_tokenizer(a.given_route, given, e, out)
    r.update(protocol=config, poi_provenance=provenance, population=str(pop),
             vocab_size=len(tokenizer), num_roads=len(bins), results={})
    for task in TASKS:
        scope = r['results'][task] = {}
        for split in SPLITS:
            ids = pop / (split + '_traj_ids.npy')
            e.check(ids, given['source_sha256'][str(ids)])
            scope[split] = write_role(task, split, sources[task], getattr(a, task),
                                     np.load(ids, allow_pickle=False), tokenizer, lut, bins, out, e)
            dump_json(out / 'run.json', r)
    r.update(source_sha256=e.hashes, output_sha256={str(p.relative_to(out)): sha256(p)
             for p in out.rglob('*') if p.is_file() and p.name != 'run.json'})


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('given-route', 'next-road', 'given-route-terminal', 'next-road-terminal', 'poi-audit', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    for key in ('given-route-terminal-sha256', 'next-road-terminal-sha256', 'poi-sha256'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('POI paired corpus is CPU only')
    for key in ('given_route', 'next_road', 'given_route_terminal', 'next_road_terminal', 'poi_audit', 'output'):
        setattr(a, key, owned(getattr(a, key)))
    e = Evidence()
    source = {p: sha256(ROOT / p) for p in {*code_paths(__file__), str(CONFIG.relative_to(ROOT))}}
    git = revision()
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    r = dict(kind=KIND, status='running', city='porto', variant='E3-c', seed=42, data_fraction=.1,
             population_policy=POLICY, test_dispatch_allowed=False, gpu_hours=0, git_revision=git,
             source_code_sha256=source, started_utc=utcnow(),
             scope='Identically sized and supervised historical POI paired corpora; no optimizer, inference or GPS evaluation.',
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out/'run.json', r)
    try:
        execute(a, out, r, e)
        e.recheck()
        if any(sha256(ROOT / p) != h for p, h in source.items()):
            raise ValueError('POI assembly implementation changed during run')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = utcnow()
        dump_json(out/'run.json', r)


if __name__ == '__main__':
    main()
