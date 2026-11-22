"""Measure training loss and RQ embedding updates for paired H4 initializations."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_codec import SIZES
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_sft_run import bind_token_initialization
from .stage4_pilot10_token_initialization import SCHEMES
from .stage4_pilot10_train_stream import JointTrainPacket


ARM_KIND = 'stage4_pilot10_token_init_training_dynamics'
PAIR_KIND = 'stage4_pilot10_token_init_dynamics_comparison'
WINDOW = 100


def loss_summary(events, steps, target_tokens, epochs):
    stream = hashlib.sha256()
    by_epoch, by_window = defaultdict(list), defaultdict(list)
    last_epoch = 0
    for step, row in enumerate(events, 1):
        plan = row['preflight']
        loss, tokens, epoch = row['loss'], row['supervised_tokens'], plan['epoch']
        if (plan['update'] != step or not last_epoch <= epoch <= last_epoch + 1 or not 1 <= epoch <= epochs
                or type(tokens) is not int or tokens <= 0 or tokens != plan['target_tokens']
                or not math.isfinite(loss) or loss < 0):
            raise ValueError('A complete ordered H4 ledger with finite answer losses is required')
        last_epoch = epoch
        item = (step, tokens, loss)
        by_epoch[epoch].append(item)
        by_window[(step - 1) // WINDOW].append(item)
        stream.update(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode() + b'\n')
    if (last_epoch != epochs or sum(len(rows) for rows in by_epoch.values()) != steps
            or sum(tokens for rows in by_epoch.values() for _, tokens, _ in rows) != target_tokens):
        raise ValueError('Loss ledger does not cover every authenticated training update and target token')

    def reduce(rows):
        total = sum(tokens for _, tokens, _ in rows)
        return dict(first_update=rows[0][0], last_update=rows[-1][0], updates=len(rows), target_tokens=total,
                    loss_per_target_token=math.fsum(loss * tokens for _, tokens, loss in rows) / total)

    return dict(schedule_sha256=stream.hexdigest(), updates=steps, target_tokens=target_tokens,
                epoch=[reduce(rows) for rows in by_epoch.values()],
                windows=[reduce(rows) for rows in by_window.values()],
                overall=reduce([row for rows in by_epoch.values() for row in rows]))


def displacement(initial, final):
    if (initial.shape != final.shape or initial.ndim != 2 or initial.shape[0] != sum(SIZES)
            or not np.isfinite(initial).all() or not np.isfinite(final).all()):
        raise ValueError('Initial and final RQ embedding arrays must cover the same finite rows')
    initial = initial.astype(np.float64)
    final = final.astype(np.float64)
    groups = np.cumsum((0, *SIZES))
    stats = {}
    for layer, (left, right) in enumerate(zip(groups[:-1], groups[1:], strict=True), 1):
        before, after = initial[left:right], final[left:right]
        delta = np.linalg.norm(after - before, axis=1)
        stats[str(layer)] = dict(rows=len(before), rows_changed=int(np.count_nonzero(delta)),
                                 displacement_rms_l2=float(np.sqrt(np.mean(delta ** 2))),
                                 displacement_median_l2=float(np.median(delta)),
                                 displacement_max_l2=float(delta.max()),
                                 mean_initial_l2=float(np.linalg.norm(before, axis=1).mean()),
                                 mean_final_l2=float(np.linalg.norm(after, axis=1).mean()))
    return stats


def saved_rows(path, vocabulary_ids, selected, width):
    order = {token: index for index, token in enumerate(vocabulary_ids)}
    if len(order) != len(vocabulary_ids) or len(set(selected)) != len(selected) or any(i not in order for i in selected):
        raise ValueError('RQ token IDs must map uniquely to the frozen added-vocabulary order')
    with safe_open(path, framework='np') as archive:
        keys = [name for name in archive.keys() if name.endswith('.trainable_tokens_delta')]
        if len(keys) != 1:
            raise ValueError('Expected one shared input/output trainable embedding table')
        array = archive.get_slice(keys[0])
        if array.get_shape() != [len(order), width]:
            raise ValueError('Adapter row order or Qwen hidden width differs')
        rows = np.stack([array[order[token], :] for token in selected])
    if rows.dtype != np.float32:
        raise ValueError('Expected the original FP32 trainable embedding rows')
    return rows


def checked_record(evidence, path, digest):
    result = evidence.record(path)
    if evidence.hashes[str(path.resolve())] != digest:
        raise ValueError('Artifact fingerprint changed: ' + str(path))
    return result


def arm_result(a, evidence):
    folder, terminal_path = owned(a.sft), owned(a.terminal)
    run = checked_record(evidence, folder / 'run.json', a.sft_sha256)
    terminal = checked_record(evidence, terminal_path, a.terminal_sha256)
    scope = dict(city=run['city'], variant='E3-a', arm='joint_1_1', seed=42, test_dispatch_allowed=False)
    if (scope['city'] not in ('chengdu', 'porto')
            or any(run.get(k) != v or terminal.get(k) != v for k, v in scope.items())
            or (run['kind'], run['mode'], run['status']) != ('stage4_pilot10_joint_sft_full', 'full', 'completed')
            or not run['gpu_hours'] > 0 or terminal['kind'] != 'stage4_pilot10_joint_sft_terminal'
            or terminal['status'] != 'passed' or terminal['sft_run'] != str(folder)
            or terminal['sft_run_sha256'] != a.sft_sha256
            or terminal['audit'].get('final_adapter_equals_last_epoch') is not True):
        raise ValueError('The independently certified complete E3-a 1:1 arm is required')

    contract = run['contract']
    source = contract['token_initialization']
    if (terminal.get('token_initialization') != source or source['scheme'] != a.scheme
            or 'continuous_inputs' in contract or 'backbone_initialization' in contract):
        raise ValueError('Need the requested certified isolated token initialization')
    journal = folder / 'steps.jsonl'
    final = folder / 'adapter' / 'adapter_model.safetensors'
    vocab = folder / 'adapter' / 'shared_vocabulary.json'
    for path, digest in ((journal, run['steps_sha256']), (final, run['adapter_sha256'][final.name]),
                         (vocab, run['adapter_sha256'][vocab.name])):
        if terminal['source_sha256'].get(str(path)) != digest:
            raise ValueError('The journal, vocabulary and weights must match the independent certification')
        evidence.check(path, digest)
    if run['adapter'] != str(final.parent) or terminal['adapter'] != str(final.parent):
        raise ValueError('The certified adapter must belong to the source arm')

    init = checked_record(evidence, owned(source['folder']) / 'run.json', source['receipt_sha256'])
    packet = JointTrainPacket(owned(init['packet']), contract['packet_sha256'], evidence=evidence)
    vocabulary_path = packet.root / 'shared_vocabulary.json'
    vocabulary = checked_record(evidence, vocab, packet.record['output_sha256'][vocabulary_path.name])
    bound, (ids, initial) = bind_token_initialization(Path(source['folder']), source['receipt_sha256'],
                                                     a.scheme, packet, vocabulary)
    if bound != source or packet.record['city'] != scope['city'] or packet.record['variant'] != scope['variant']:
        raise ValueError('The exact source initialization and task population must be preserved')
    with journal.open() as stream:
        loss = loss_summary(map(json.loads, stream), run['optimizer_steps'], run['trained_target_tokens'],
                            run['budget']['epochs'])
    rows = saved_rows(final, vocabulary['added_ids'], ids, initial.shape[1])
    match = {key: contract[key] for key in ('packet_sha256', 'preflight_sha256', 'base_model_sha256', 'config',
                                              'planned_updates', 'sdpa_backend', 'torch', 'cuda')}
    return dict(**scope, split='train', scheme=a.scheme, initialization=source, sft=str(folder),
                sft_sha256=a.sft_sha256, terminal=str(terminal_path), terminal_sha256=a.terminal_sha256,
                training_gpu_hours=run['gpu_hours'], training_device=contract['device'],
                inference_model_calls=0, training_contract=match, training_loss=loss,
                rq_row_displacement_by_level=displacement(initial.numpy(), rows))


def pair_result(a, evidence):
    arms = {}
    for scheme in SCHEMES:
        filename, digest = getattr(a, scheme)
        path = owned(filename)
        r = checked_record(evidence, path, digest)
        verify_code(r, evidence, paths=code_paths(__file__))
        want = dict(kind=ARM_KIND, status='completed', scheme=scheme, variant='E3-a', arm='joint_1_1',
                    split='train', seed=42, test_dispatch_allowed=False, inference_model_calls=0)
        if any(r.get(k) != v for k, v in want.items()):
            raise ValueError('Expected completed authenticated training report for ' + scheme)
        arms[scheme] = r
    random, projected = (arms[scheme] for scheme in SCHEMES)
    common = ('city', 'training_contract')
    if (any(random[k] != projected[k] for k in common) or random['sft_sha256'] == projected['sft_sha256']
            or any(random['initialization'][k] != projected['initialization'][k]
                   for k in ('receipt_sha256', 'rows_sha256'))):
        raise ValueError('Training streams must be from distinct fits of one registered initialization pair')
    a_loss, b_loss = (r['training_loss'] for r in (random, projected))
    if a_loss['schedule_sha256'] != b_loss['schedule_sha256']:
        raise ValueError('Optimizer samples or target counts differ across arms')

    def contrast(left, right):
        metric = 'loss_per_target_token'
        if {k: v for k, v in left.items() if k != metric} != {k: v for k, v in right.items() if k != metric}:
            raise ValueError('Loss statistics do not cover identical optimizer updates')
        return dict(first_update=left['first_update'], last_update=left['last_update'],
                    target_tokens=left['target_tokens'], random=left[metric], projected=right[metric],
                    projected_minus_random=right[metric]-left[metric])

    return dict(city=random['city'], variant='E3-a', arm='joint_1_1', split='train', test_dispatch_allowed=False, inference_model_calls=0,
                schedule_sha256=a_loss['schedule_sha256'], overall=contrast(a_loss['overall'], b_loss['overall']),
                by_epoch=[contrast(l, r) for l, r in zip(a_loss['epoch'], b_loss['epoch'], strict=True)],
                by_update_window=[contrast(l, r) for l, r in zip(a_loss['windows'], b_loss['windows'], strict=True)],
                rq_row_displacement_by_level={key: row['rq_row_displacement_by_level'] for key, row in arms.items()},
                training_devices={key: row['training_device'] for key, row in arms.items()},
                same_training_gpu_model=random['training_device'] == projected['training_device'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    arm = modes.add_parser('arm')
    arm.add_argument('--scheme', choices=SCHEMES, required=True)
    for name in ('sft', 'sft-sha256', 'terminal', 'terminal-sha256'):
        arm.add_argument('--' + name, required=True)
    pair = modes.add_parser('pair')
    for scheme in SCHEMES:
        pair.add_argument('--' + scheme, nargs=2, metavar=('REPORT', 'SHA256'), required=True)
    for mode in (arm, pair):
        mode.add_argument('--output', required=True)
    a = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Training dynamics are CPU only')
    out = owned(a.output)
    if out.exists():
        raise FileExistsError(out)
    git = revision()
    hashes = {key: sha256(ROOT / key) for key in code_paths(__file__)}
    evidence = Evidence()
    result = arm_result(a, evidence) if a.mode == 'arm' else pair_result(a, evidence)
    evidence.recheck()
    if any(sha256(ROOT / key) != digest for key, digest in hashes.items()):
        raise ValueError('Training dynamics code changed during observation')
    dump_json(out, dict(kind=ARM_KIND if a.mode == 'arm' else PAIR_KIND, status='completed', gpu_hours=0,
                        git_revision=git, source_code_sha256=hashes, source_sha256=evidence.hashes, **result,
                        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                        finished_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
