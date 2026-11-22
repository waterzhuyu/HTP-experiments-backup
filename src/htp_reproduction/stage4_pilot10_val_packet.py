"""Seal the exact prompt-only VAL inputs for the seven H4 tasks."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage2_text import assistant_prefix
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_preflight import load_stage4_producer
from .stage4_pilot10_joint_schedule import ALL_TASKS
from .stage4_pilot10_od_corpus import VARIANTS, artifact_for, audited_qwen_tokenizer


PROMPT_SCHEMA = pa.schema([
    ('traj_id', pa.int64()), ('input_ids', pa.list_(pa.int32())),
    ('prefix_tokens', pa.int32()), ('match_status', pa.string()), ('prompt_sha256', pa.string()),
])


def extract_prefixes(rows, tokenizer, capacity, *, labeled):
    prompts = [assistant_prefix(row['prompt']) for row in rows]
    replayed = tokenizer(prompts, padding=False, truncation=False, add_special_tokens=True)['input_ids']
    vocabulary_size = len(tokenizer)
    result = []
    for row, replay in zip(rows, replayed, strict=True):
        p, tokens = row['prefix_tokens'], row['input_ids']
        target = row['target_tokens'] if labeled else 0
        if (type(row['traj_id']) is not int or row['traj_id'] < 0
                or not isinstance(row['match_status'], str) or type(p) is not int or not 0 < p < capacity
                or type(target) is not int or target < int(labeled) or p + target != len(tokens)
                or len(tokens) > capacity or (labeled and tokens[-1] != tokenizer.eos_token_id)
                or tokens[:p] != replay or any(not 0 <= i < vocabulary_size for i in replay)):
            raise ValueError('Original VAL assistant prefix cannot be replayed exactly')
        digest = hashlib.sha256(np.asarray(replay, dtype='<i4').tobytes()).hexdigest()
        result.append(dict(traj_id=row['traj_id'], input_ids=replay, prefix_tokens=p,
                           match_status=row['match_status'], prompt_sha256=digest))
    return result


def task_packet(task, spec, proof, ids, tokenizer, capacity, output, evidence):
    expected = len(ids)
    labeled = spec.get('eligible', spec.get('samples'))
    unsupported = spec.get('unsupported', 0)
    if spec['status'] != 'completed' or labeled + unsupported != expected:
        raise ValueError('VAL task does not cover the requested population')
    rows = []
    for has_label, shards, count in (
            (True, spec['shards'], labeled), (False, spec.get('unsupported_shards', []), unsupported)):
        before = len(rows)
        columns = ['traj_id', 'prompt', 'input_ids', 'prefix_tokens', 'match_status']
        if has_label:
            columns.append('target_tokens')
        for shard in shards:
            path = owned(shard['path'])
            if proof.get(str(path)) != shard['sha256']:
                raise ValueError('VAL shard is absent from its exact source verification')
            evidence.check(path, shard['sha256'])
            table = pq.read_table(path, columns=columns)
            if table.num_rows != shard['rows']:
                raise ValueError('VAL shard row count differs')
            for batch in table.to_batches(max_chunksize=128):
                rows.extend(extract_prefixes(batch.to_pylist(), tokenizer, capacity, labeled=has_label))
        if len(rows) - before != count:
            raise ValueError('Missing supported or unsupported VAL prompts')
    rows.sort(key=lambda row: row['traj_id'])
    if not np.array_equal([row['traj_id'] for row in rows], ids):
        raise ValueError('Every canonical VAL trip must have exactly one prompt per task')
    name = task + '.parquet'
    pq.write_table(pa.Table.from_pylist(rows, schema=PROMPT_SCHEMA), output / name, compression='zstd')
    lengths = [row['prefix_tokens'] for row in rows]
    return dict(requested=expected, labeled_for_scoring=labeled, unsupported=unsupported,
                prefix_tokens=sum(lengths), max_prefix_tokens=max(lengths), file=name,
                sha256=sha256(output / name))


def inputs(a, evidence):
    u, up = load_stage4_producer(a.u_verification, a.u_verification_sha256,
        'stage4_pilot10_understanding_corpora_verification', a.city, a.variant, evidence)
    od, op = load_stage4_producer(a.od_verification, a.od_verification_sha256,
        'stage4_pilot10_od_corpus_verification', a.city, a.variant, evidence)
    suffix = a.variant.lower().replace('-', '')
    stem = f'stage2_{a.city}_{suffix}_pilot10_given_route_corpus'
    gp = evidence.record(artifact_for('checks', stem + '_terminal_seed42_attempt1.json'))
    expected = dict(kind='stage2_pilot10_task_terminal_verification', status='passed', city=a.city,
                    variant=a.variant, task='given_route', seed=42, test_dispatch_allowed=False)
    if any(gp.get(k) != v for k, v in expected.items()):
        raise ValueError('Own given-route terminal required')
    source = owned(gp['corpus'])
    evidence.check(source / 'run.json', gp['source_run_sha256'])
    g = json.loads((source / 'run.json').read_text())
    if (not (g['counts'] == u['counts'] == od['counts'])
            or not (g['population_manifest'] == u['population_manifest'] == od['population_manifest'])
            or set(g['counts']) != {'train', 'validation'}):
        raise ValueError('Seven tasks must use the same frozen pilot10 population')
    tok, capacity, tok_path, vocab = audited_qwen_tokenizer(a.city, a.variant, g['counts'], evidence)
    if (g['context_capacity'] != capacity or od['context_capacity'] != capacity or u['context_capacity'] != capacity
            or len(tok) != od['vocabulary_size'] or len(tok) != u['vocabulary_size']
            or od['tokenizer'] != tok_path or u['tokenizer'] != tok_path):
        raise ValueError('A task uses a different shared Qwen encoding')
    manifest = owned(g['population_manifest'])
    selected = {}
    for split in ('train', 'validation'):
        idx = manifest / (split + '_traj_ids.npy')
        evidence.check(idx, up['source_sha256'][str(idx)])
        data = np.load(idx, allow_pickle=False)
        if (data.shape != (g['counts'][split],) or data.dtype.kind not in 'iu'
                or np.any(data < 0) or np.any(data[1:] <= data[:-1])):
            raise ValueError('Invalid canonical population IDs')
        selected[split] = data
    if np.intersect1d(selected['train'], selected['validation']).size:
        raise ValueError('VAL contains TRAIN IDs')
    tasks = {
        'given_route': (g['splits']['validation'], gp['verified_artifact_sha256']),
        'origin_destination': (od['splits']['validation'], op['source_sha256']),
    }
    tasks.update((name, (spec, up['source_sha256'])) for name, spec in u['splits']['validation'].items())
    if set(tasks) != set(ALL_TASKS):
        raise ValueError('Exactly seven H4 VAL inputs are required')
    return selected['validation'], tasks, tok, capacity, vocab, g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=('chengdu', 'porto'))
    p.add_argument('--variant', required=True, choices=VARIANTS)
    for key in ('u-verification', 'od-verification', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    for key in ('u-verification-sha256', 'od-verification-sha256'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('VAL prompt sealing is CPU only')
    e = Evidence()
    out = owned(a.output)
    out.mkdir(parents=True, exist_ok=False)
    code = {name: sha256(ROOT / name) for name in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_val_prompt_packet', status='running', seed=42, split='validation',
             city=a.city, variant=a.variant, test_dispatch_allowed=False, gpu_hours=0,
             git_revision=revision(), source_code_sha256=code,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             task_order=list(ALL_TASKS), tasks={})
    dump_json(out / 'run.json', r)
    try:
        ids, tasks, tok, capacity, vocab, source = inputs(a, e)
        r.update(validation_rows=len(ids), context_capacity=capacity, num_roads=source['num_roads'],
                 vocabulary_size=vocab['vocabulary_size'], pad_token_id=tok.pad_token_id,
                 tokenizer_files={n: h for n, h in source['output_sha256'].items() if
                                  n.startswith('tokenizer/') or n == 'shared_vocabulary.json'})
        for task in ALL_TASKS:
            spec, proof = tasks[task]
            r['tasks'][task] = task_packet(task, spec, proof, ids, tok, capacity, out, e)
            print(json.dumps(dict(task=task, **r['tasks'][task])), flush=True)
        e.recheck()
        if any(sha256(ROOT / name) != h for name, h in code.items()):
            raise ValueError('VAL exporter source changed')
        r.update(status='completed', source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
