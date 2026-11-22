"""Publish Porto E5 threshold aliases only for a verified identical working point."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_sft_source import pin_owned_files
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import stage3_e5_pilot10_val as val

KIND = 'stage3_e5_pilot10_equivalent_rule_workpoint'
LAYOUTS = ('rule_gap0s', 'rule_gap15s', 'rule_gap30s')
PLAN_KEYS = ('city', 'task', 'task_counts', 'population_manifest', 'config', 'budget',
             'training_token_accounting', 'complete_epoch_samplers', 'base_model_files_sha256',
             'selected_train_rows')
SIZES = {'train': 51377, 'validation': 2422}


def checked_inputs(task, proof, evidence):
    val.required(proof, dict(kind='stage3_e5_pilot10_rule_arm_input_equivalence',
                            status='completed', seed=42, reference_layout=LAYOUTS[0],
                            compared_layouts=list(LAYOUTS[1:]), test_dispatch_allowed=False,
                            validation_model_calls=0, sft_updates=0))
    pairs = proof['results']['porto'][task]
    if set(pairs) != set(LAYOUTS[1:]):
        raise ValueError('Both Porto alternatives must have been audited')
    for pair in pairs.values():
        val.required(pair, dict(same_production_inputs=True, exact_frozen_checkpoint=True,
                                exact_tokenizer_inventory=True, exact_training_plan=True))
        for split, rows in SIZES.items():
            val.required(pair['shards'][split], dict(rows=rows, equal_shards=(rows + 1023) // 1024,
                                                    different_shards=0))

    pinned = proof['source_sha256']
    paths = {}
    members = {}
    reference = None
    for layout in LAYOUTS:
        name = f'stage3_porto_e5_{layout}_pilot10_{task}_sft_cpu_preflight_seed42_attempt1'
        path = ROOT / 'artifacts/checks' / name
        checksum = pinned[str(path / 'run.json')]
        pre = val.read_bound(path / 'run.json', checksum, evidence)
        val.required(pre, dict(status='completed', city='porto', task=task, layout=layout,
                               seed=42, task_counts=SIZES, test_dispatch_allowed=False))
        verify_code(pre, evidence, paths=val.PRE_SOURCES)
        corpus = val.train.source_arguments(pre, path).corpus
        digest = pre['source_task_run_sha256']
        if pinned[str(corpus / 'run.json')] != digest:
            raise ValueError('The exact audited corpus manifest is required')
        data = val.read_bound(corpus / 'run.json', digest, evidence)
        verify_code(data, evidence, paths=val.CORPUS_SOURCES)
        inputs = {n: h for n, h in data['output_sha256'].items()
                  if n.startswith(('tokenizer/', 'train/', 'validation/')) or n == 'shared_vocabulary.json'}
        workload = ({k: pre[k] for k in PLAN_KEYS}, pre['model_provenance']['checkpoint_sha256'],
                    {n: h for n, h in inputs.items() if n.startswith('tokenizer/') or n == 'shared_vocabulary.json'})
        if reference is None:
            reference = workload
        elif workload != reference:
            raise ValueError('Porto rule checkpoint, vocabulary or physical training workload changed')
        for name, h in inputs.items():
            asset = corpus / name
            if asset.resolve() != asset or pinned[str(asset)] != h:
                raise ValueError('An input file differs from the audited scope')
            evidence.check(asset, h)
        paths[layout] = (path, pre, checksum)
        members[layout] = dict(preflight=str(path), preflight_sha256=checksum,
                               corpus=str(corpus), corpus_sha256=digest)
    return paths, members


def publish(task, paths, inference, inference_sha, score, score_sha, evidence):
    cap = 1024 if task == 'given_route' else 1
    pre_path, pre, pre_digest = paths[LAYOUTS[0]]
    shared = dict(kind=val.KIND, status='completed', city='porto', layout=LAYOUTS[0], task=task,
                  seed=42, split='validation', test_dispatch_allowed=False,
                  preflight=str(pre_path), preflight_sha256=pre_digest,
                  requested_unique_samples=SIZES['validation'], max_new_tokens=cap, sdpa_backend='math',
                  model_provenance=pre['model_provenance'])
    raw = val.read_bound(inference / 'run.json', inference_sha, evidence)
    scored = val.read_bound(score / 'run.json', score_sha, evidence)
    val.required(raw, dict(shared, mode='infer', batch_size=val.BATCH_SIZE, completed_samples=SIZES['validation'],
                           full_unique_coverage=True, adapter_origin='own_e5_fit'))
    val.required(scored, dict(shared, mode='score', inference_sha256=inference_sha,
                              adapter_origin='own_e5_fit', gps_decode_executed=task == 'given_route'))
    val.required(scored['prediction_audit'], dict(rows=SIZES['validation'], batches=(SIZES['validation'] + val.BATCH_SIZE - 1) // val.BATCH_SIZE,
                 all_ids_prefixes_stop_flags_and_journal_verified=True))
    if raw['gpu_hours'] <= 0:
        raise ValueError('Canonical arm requires completed real GPU inference')
    verify_code(raw, evidence, paths=val.sources())
    verify_code(scored, evidence, paths=val.sources())
    for key in ('sft_run', 'sft_sha256', 'terminal', 'terminal_sha256'):
        if raw[key] != scored[key]:
            raise ValueError('Inference and score must use the same independently certified fit')
    bound = SimpleNamespace(preflight=pre_path, preflight_sha256=pre_digest,
        sft_run=owned(Path(raw['sft_run'])), sft_sha256=raw['sft_sha256'],
        terminal=owned(Path(raw['terminal'])), terminal_sha256=raw['terminal_sha256'])
    val.own_training(bound, pre, evidence)
    val.shard_names(raw, inference, SIZES['validation'], journal=True)
    pin_owned_files(evidence, inference, raw['output_sha256'] | {'run.json': inference_sha})
    metrics_path = score / 'metrics.json'
    metrics = val.read_bound(metrics_path, scored['metrics_sha256'], evidence)
    if scored['source_sha256'].get(str(inference / 'run.json')) != inference_sha:
        raise ValueError('Score provenance does not bind the canonical predictions')
    return dict(inference=str(inference), inference_sha256=inference_sha, score=str(score),
                score_sha256=score_sha, metrics_path=str(metrics_path),
                metrics_sha256=scored['metrics_sha256'], metrics=metrics,
                sft_sha256=raw['sft_sha256'], terminal_sha256=raw['terminal_sha256'],
                inference_gpu_hours=raw['gpu_hours'], cap=cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('given_route', 'destination'), required=True)
    for name in ('equivalence', 'output', 'inference', 'score'):
        parser.add_argument('--' + name, type=lambda p: owned(Path(p)), required=name in ('equivalence', 'output'))
    for name in ('equivalence', 'inference', 'score'):
        parser.add_argument('--' + name + '-sha256', required=name == 'equivalence')
    a = parser.parse_args()
    archive = (a.inference, a.inference_sha256, a.score, a.score_sha256)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or (any(archive) and not all(archive)):
        parser.error('Use CPU-only visibility and provide both sealed result artifacts when publishing')
    torch.set_num_threads(1)
    e = Evidence()
    hashes = {p: sha256(ROOT / p) for p in code_paths(__file__)}
    r = dict(kind=KIND, status='running', city='porto', task=a.task,
             mode='publish' if all(archive) else 'preflight', seed=42,
             equivalence=str(a.equivalence), equivalence_sha256=a.equivalence_sha256,
             test_dispatch_allowed=False, sft_updates=0, validation_model_calls=0, gpu_hours=0,
             git_revision=revision(), source_code_sha256=hashes, started_utc=val.train.utcnow(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    with a.output.open('x') as handle:
        json.dump(r, handle)
    try:
        eq = val.read_bound(a.equivalence, a.equivalence_sha256, e)
        paths, members = checked_inputs(a.task, eq, e)
        r.update(reference_layout=LAYOUTS[0], layouts=members)
        if all(archive):
            r['shared_workpoint'] = publish(a.task, paths, *archive, e)
            r['independently_trained_layouts'] = [LAYOUTS[0]]
        verify_code(r, e, paths=code_paths(__file__))
        e.recheck()
        r.update(status='completed', source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = val.train.utcnow()
        dump_json(a.output, r)


if __name__ == '__main__':
    main()

