"""Certify exact E3-c and E5 road_only inputs before sharing a baseline adapter."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_portable_evaluate import required
from .stage2_pilot10_portable_sft_run import SOURCES as E3_TRAIN_SOURCES
from .stage2_pilot10_sft_source import pin_owned_files
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_math_sft import source_arguments, utcnow
from .stage3_e5_pilot10_sft_preflight import SOURCES as E5_PRE_SOURCES
from .stage3_e5_pilot10_training import code_paths, verify_code
from .verify_stage2_pilot10_portable_sft import SOURCES as E3_TERMINAL_SOURCES


KIND = 'stage3_e5_pilot10_road_baseline_equivalence'


def read_bound(path, digest, evidence):
    evidence.check(path, digest)
    return json.loads(path.read_bytes())


def compare_corpora(a, evidence):
    pre = read_bound(a.preflight/'run.json', a.preflight_sha256, evidence)
    required(pre, dict(kind='stage3_e5_pilot10_sft_cpu_preflight', status='completed', layout='road_only',
                       seed=42, data_fraction=.1, test_dispatch_allowed=False))
    verify_code(pre, evidence, paths=E5_PRE_SOURCES)
    opts = source_arguments(pre, a.preflight)
    snap = read_bound(a.snapshot, a.snapshot_sha256, evidence)
    matches = [s for s in snap['tasks'] if (s['city'], s['task'], s['variant']) ==
               (opts.city, opts.task, 'E3-c')]
    if len(matches) != 1:
        raise ValueError('Unique certified E3-c/city/task source required')
    entry = matches[0]
    e3 = ROOT/entry['corpus']
    source = e3/'run.json'
    stage2_sha = snap['files'][str(source.relative_to(ROOT))]
    left = read_bound(source, stage2_sha, evidence)
    lineage = ROOT/entry['terminal']
    check = read_bound(lineage, snap['files'][entry['terminal']], evidence)
    required(check, dict(kind='stage2_pilot10_task_terminal_verification', status='passed',
                         city=opts.city, task=opts.task, variant='E3-c', source_run_sha256=stage2_sha))
    e5 = opts.corpus
    right = read_bound(e5/'run.json', pre['source_task_run_sha256'], evidence)
    for manifest in (left, right):
        required(manifest, dict(status='completed', city=opts.city, task=opts.task, seed=42,
                                counts=pre['task_counts'], test_dispatch_allowed=False))
    digest = left['model_provenance']['checkpoint_sha256']
    if (digest != right['model_provenance']['checkpoint_sha256']
            or digest != pre['model_provenance']['checkpoint_sha256']
            or left['context_capacity'] != right['context_capacity']
            or left['vocabulary'] != right['vocabulary']):
        raise ValueError('Tokenizer layout, checkpoint, or model bounds differ')
    names = {x for x in left['output_sha256'] if x.startswith('tokenizer/')} | {'shared_vocabulary.json'}
    if not names.issuperset({'tokenizer/tokenizer.json', 'shared_vocabulary.json'}):
        raise ValueError('Complete shared tokenizer and vocabulary required')
    for name in names:
        digest = left['output_sha256'][name]
        if right['output_sha256'].get(name) != digest:
            raise ValueError('Token IDs or vocabulary configuration differ')
        for folder in (e3, e5):
            evidence.check(folder/name, digest)
    compared = {}
    for split in ('train', 'validation'):
        rows = 0
        for i, (a_shard, b_shard) in enumerate(zip(left['splits'][split]['shards'],
                                                  right['splits'][split]['shards'], strict=True)):
            name = f'{split}/chunk_{i:06d}.parquet'
            paths = [e3/name, e5/name]
            for spec, path, manifest in zip((a_shard, b_shard), paths, (left, right), strict=True):
                if str(path) != spec['path'] or spec['sha256'] != manifest['output_sha256'][name]:
                    raise ValueError('Corpus does not own the attested shard')
                evidence.check(path, spec['sha256'])
            x, y = (pq.read_table(path) for path in paths)
            if not x.equals(y) or not (x.num_rows == a_shard['rows'] == b_shard['rows']):
                raise ValueError('Saved TRAIN or VAL task tables differ')
            rows += x.num_rows
        if rows != pre['task_counts'][split]:
            raise ValueError('Comparison misses selected task rows')
        compared[split] = rows
    return dict(city=opts.city, task=opts.task, layout='road_only', rows_compared=compared,
                e5_corpus=str(e5), e5_corpus_sha256=pre['source_task_run_sha256'],
                e3_corpus=str(e3), e3_corpus_sha256=stage2_sha,
                tokenizer_checkpoint_sha256=pre['model_provenance']['checkpoint_sha256'],
                exact_all_columns=True, exact_shared_tokenizer=True)


def old_adapter(a, pre, proof, evidence):
    """Authenticate the matched E3 fit, allowing a byte-verified adapter copy."""
    r = read_bound(a.sft_run/'run.json', a.sft_sha256, evidence)
    expected = {k: pre[k] for k in ('city', 'task', 'config', 'budget', 'base_model', 'base_model_files_sha256',
                                 'population_manifest', 'population_policy', 'task_counts',
                                 'selected_train_rows', 'training_token_accounting')}
    required(r, dict(kind='stage2_pilot10_sft', execution_variant='portable_certified_task_corpus',
                     status='completed', mode='full', seed=42, variant='E3-c', sdpa_backend='math',
                     completed_epochs=2, all_selected_training_completed=True, engineering_only=False,
                     data_fraction=.1, optimizer_steps=pre['budget']['total_updates'],
                     source_task_run_sha256=proof['e3_corpus_sha256'],
                     corpus=proof['e3_corpus'], test_dispatch_allowed=False, **expected))
    if r['model_provenance']['checkpoint_sha256'] != proof['tokenizer_checkpoint_sha256']:
        raise ValueError('E3 training used different native tokenizer bytes')
    for epoch, plan in zip(r['epochs'], pre['complete_epoch_samplers'], strict=True):
        if (epoch['index_order_sha256'] != plan['index_sha256']
                or epoch['traj_id_order_sha256'] != plan['traj_id_order_sha256']
                or epoch['samples'] != plan['rows']):
            raise ValueError('E3 training did not visit the exact E5 update schedule')
    verify_code(r, evidence, paths=E3_TRAIN_SOURCES)
    verification = read_bound(a.terminal, a.terminal_sha256, evidence)
    required(verification, dict(kind='stage2_pilot10_portable_sft_terminal', status='passed',
        city=r['city'], task=r['task'], variant='E3-c', seed=42, sft_run=r['output'],
        source_git_revision=r['git_revision'], source_run_sha256=a.sft_sha256, test_dispatch_allowed=False))
    verify_code(verification, evidence, paths=E3_TERMINAL_SOURCES)
    required(verification['training_audit'], dict(final_adapter_equals_epoch2=True, optimizer_layout_verified=True,
        all_step_and_epoch_traj_id_orders_verified=True, verified_updates=r['optimizer_steps'],
        canonical_train_visits=r['budget']['full_samples_over_training']))
    original = Path(r['adapter'])
    adapter = a.sft_run/'adapter'
    if original != Path(r['output'])/'adapter':
        raise ValueError('Original adapter path differs from its certified producer')
    pin_owned_files(evidence, adapter, r['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'shared_vocabulary.json', 'tokenizer.json'))
    if (verification['artifact_sha256'].get(str(Path(r['output'])/'run.json')) != a.sft_sha256
            or any(verification['artifact_sha256'].get(str(original/name)) != h
                   for name, h in r['adapter_sha256'].items())):
        raise ValueError('Terminal and training must attest identical original adapter files')
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('preflight', 'snapshot', 'output'):
        p.add_argument('--'+key, type=lambda x: owned(Path(x)), required=True)
    for key in ('preflight', 'snapshot'):
        p.add_argument('--'+key+'-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Baseline input equivalence is a CPU audit')
    evidence = Evidence()
    paths = code_paths(__file__)
    record = dict(kind=KIND, status='running', seed=42, gpu_hours=0, test_dispatch_allowed=False,
        git_revision=revision(), preflight=str(a.preflight), preflight_sha256=a.preflight_sha256,
        snapshot_sha256=a.snapshot_sha256, started_utc=utcnow(),
        source_code_sha256={n: sha256(ROOT/n) for n in paths},
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.touch(exist_ok=False)
    dump_json(a.output, record)
    try:
        record.update(compare_corpora(a, evidence))
        verify_code(record, evidence, paths=paths)
        evidence.recheck()
        record.update(status='passed', source_sha256=evidence.hashes.copy())
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['finished_utc'] = utcnow()
        dump_json(a.output, record)


if __name__ == '__main__':
    main()
