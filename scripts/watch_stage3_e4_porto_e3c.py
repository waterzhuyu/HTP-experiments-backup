#!/usr/bin/env python3
"""Finish Porto's three E3-c E4 arms through their exact two-task VAL pairing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from watch_e2_chengdu_raw import call, exists
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import CPU, GpuUnavailable, digest, read_expected, run_owned


CITY = 'porto'
PREFIX = 'stage3_porto_e4_pilot10'
PACKET = f'artifacts/stage3_tasks/{PREFIX}_train_packet_seed42_20261122_attempt1'
PACKET_SHA = '9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a'
FEATURES = f'artifacts/diagnostics/{PREFIX}_start_features_4090s_from_3090s_cpu_seed42_20261122_attempt1'
FEATURES_SHA = '07041eacc3209f2a4f36303e40112c475ea312e75aca04cb68282da33407adc6'
READY = f'artifacts/checks/{PREFIX}_distill_weak_primary_readiness_20261122_attempt1.json'
BACKUP_READY = f'artifacts/checks/{PREFIX}_distill_weak_fallback_readiness_3090s_20261122_attempt1.json'
BACKUP_READY_SHA = 'de5ca6d3e1cd4c4abfb3be7c5e838bc7ce998aecc85abc17b27ed2faf5dfd14a'
TRAINER = 'scripts/run_e4_pilot10_20261122.sh'
VALIDATOR = 'scripts/run_e4_pilot10_val_20261122.sh'
WEAK = 'distill_weak'
EXISTING = {'baseline': ('532067', '1191247305'), 'distill': ('532072', '1191247345')}
TASKS = ('next_road', 'given_route')
PUBLIC = {
    'next_road': ('cb80ff600783d95758b2e0cbb5094c7041df8138607c230cd210c9f9f64356a9', 2364, 595548),
    'given_route': ('8650afb1e0324b0a0cc0b7d9e91e60626656365f4a8f239b70bf498bcff42e0e', 2422, 641838),
}
PROCESS = r"""
from pathlib import Path
import sys

pid, tick, arm, check_owner = sys.argv[1:]
path = Path('/proc') / pid
try:
    stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    args = (path / 'cmdline').read_bytes().decode().split('\0')
except FileNotFoundError:
    print('gone')
else:
    if stat[0] == 'Z' or stat[19] != tick:
        print('gone')
    elif check_owner == '1' and not (
        ('/tmp/htp_wait_porto_e4_val_3090s_20261122.sh' in args and arm in args)
        or ('scripts/run_e4_pilot10_val_20261122.sh' in args and arm in args and '--infer-only' in args)):
        raise ValueError(f'Unexpected E4 validation owner: {pid}')
    else:
        print('live')
"""
CHECK_PRIMARY = r"""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from htp_reproduction.common import dump_json, revision
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e4_pilot10_student_sft import TrainData, bind_base

torch.set_num_threads(1)
packet, packet_sha, features, feature_sha, output = sys.argv[1:]
evidence = Evidence()
args = SimpleNamespace(packet=owned(Path(packet)), packet_sha256=packet_sha, features=owned(Path(features)),
                       features_sha256=feature_sha, mode='full', arm='distill_weak')
data = TrainData(args, evidence)
base = bind_base(evidence)
counts = np.bincount(data.weak).tolist()
if (data.n != 51377 or len(data.weak) != data.n or counts != [13028, 25564, 12785]
        or data.features.shape != (2266141, 256) or data.record['planned_updates'] != 3172):
    raise ValueError('Exact Porto E3-c teacher and TRAIN-only weak label expectations differ')
evidence.recheck()
dump_json(Path(output), dict(kind='stage3_e4_porto_e3c_weak_readiness', status='passed', city='porto',
    variant='E3-c', arm='distill_weak', seed=42, split='train', test_dispatch_allowed=False, gpu_hours=0,
    weak_counts=counts, weak_train_rows=len(data.weak), feature_width=data.features.shape[1],
    train_road_rows=len(data.features), optimizer_updates_verified=data.record['planned_updates'],
    actual_optimizer_updates=0, git_revision=revision(), packet_sha256=packet_sha, features_sha256=feature_sha,
    base_model_files_sha256=base, source_sha256=evidence.hashes))
"""


def student(arm, attempt):
    run = f'{PREFIX}_{arm}_student_seed42_20261122_{attempt}'
    return f'artifacts/runs/porto/{run}', f'artifacts/checks/{run}_terminal.json'


def prediction(arm, task, attempt):
    return f'artifacts/inference/{PREFIX}_{arm}_{task}_val_seed42_20261122_{attempt}'


def score_path(arm, task, attempt):
    return f'artifacts/diagnostics/{Path(prediction(arm, task, attempt)).name}_scored'


def ready():
    for host in (PRIMARY, BACKUP):
        for path, want in ((PACKET + '/run.json', PACKET_SHA), (FEATURES + '/run.json', FEATURES_SHA)):
            if digest(host, path) != want:
                raise ValueError(f'{host}: Approved E4 TRAIN manifest differs')
        for task, (layout, labels, tokens) in PUBLIC.items():
            suffix = '_3090s' if host == BACKUP else ''
            path = f'artifacts/checks/{PREFIX}_{task}_val_preflight{suffix}_seed42_20261122_attempt1/run.json'
            read_expected(host, path, kind='stage3_e4_pilot10_eval', operation='preflight', status='completed',
                          city=CITY, variant='E3-c', task=task, packet_sha256=PACKET_SHA, requested=2422, labeled=labels,
                          prefix_tokens=tokens, public_layout_sha256=layout, seed=42, test_dispatch_allowed=False,
                          type_evaluation_allowed=False)
    for script in (TRAINER, VALIDATOR):
        if digest(PRIMARY, script) != digest(BACKUP, script):
            raise ValueError('E4 phase launcher bytes differ across hosts')
    if digest(BACKUP, BACKUP_READY) != BACKUP_READY_SHA:
        raise ValueError('Expected authentic backup weak-label certificate')
    if not exists(PRIMARY, READY):
        run_owned(PRIMARY, 'stage3_porto_e4_e3c_weak_primary_readiness', [
            *CPU, '-c', CHECK_PRIMARY, PACKET, PACKET_SHA, FEATURES, FEATURES_SHA, READY])
    for host, path in ((PRIMARY, READY), (BACKUP, BACKUP_READY)):
        read_expected(host, path, status='passed', city=CITY, arm=WEAK, seed=42, split='train',
                      test_dispatch_allowed=False, packet_sha256=PACKET_SHA, features_sha256=FEATURES_SHA,
                      optimizer_updates_verified=3172, actual_optimizer_updates=0,
                      weak_train_rows=51377, train_road_rows=2266141, weak_counts=[13028, 25564, 12785], feature_width=256)
        print(f'{host}: weak-label TRAIN and frozen two-task VAL validated, {digest(host, path)}', flush=True)


def complete_fit(host, arm, attempt):
    sft, terminal = student(arm, attempt)
    r = read_expected(host, terminal, kind='stage3_e4_pilot10_student_sft_terminal', status='passed',
                      variant='E3-c', city=CITY, arm=arm, packet_sha256=PACKET_SHA, seed=42,
                      test_dispatch_allowed=False, source_run_sha256=digest(host, f'{sft}/run.json'))
    read_expected(host, f'{sft}/run.json', kind='stage3_e4_pilot10_student_sft', mode='full', status='completed',
                  arm=arm, city=CITY, packet_sha256=PACKET_SHA, seed=42, planned_updates=3172,
                  counts_for_formal_comparison=True, test_dispatch_allowed=False,
                  features_sha256=None if arm == 'baseline' else FEATURES_SHA)
    return sft, terminal, r


def inference_ready(host, arm, attempt):
    for task in TASKS:
        path = f'{prediction(arm, task, attempt)}/run.json'
        if not exists(host, path):
            return False
        r = read_expected(host, path, operation='infer', variant='E3-c', city=CITY, task=task, arm=arm,
                          packet_sha256=PACKET_SHA, requested=2422, test_dispatch_allowed=False)
        if r['status'] == 'failed':
            raise RuntimeError(f'{host}: existing inference failed, {path}')
        if r['status'] != 'completed':
            return False
    return True


def legacy(arm):
    attempt = '3090s_attempt1'
    pid, tick = EXISTING[arm]
    first = True
    while True:
        try:
            if inference_ready(BACKUP, arm, attempt):
                complete_fit(BACKUP, arm, attempt)
                return score(BACKUP, arm, attempt)
            alive = call(BACKUP, 'python3', '-c', PROCESS, pid, tick, arm, '1' if first else '0')
            if alive != 'live':
                raise RuntimeError(f'Existing Porto E4 {arm} owner exited before both predictions completed')
            if first:
                print(f'Retained existing Porto E4 {arm} training-to-VAL watcher PID {pid}/{tick}', flush=True)
                first = False
        except (OSError, subprocess.TimeoutExpired):
            pass
        time.sleep(45)


def idle(hosts):
    while True:
        for host in hosts:
            try:
                gpus = status(host)['idle']
            except (OSError, subprocess.SubprocessError):
                continue
            for gpu in gpus:
                yield host, gpu
        time.sleep(45)


def weak():
    for host, gpu in idle((PRIMARY, BACKUP)):
        attempt = f'{host}_e3c_weak_workflow_attempt1'
        try:
            run_owned(host, f'{PREFIX}_{attempt}_sft',
                      ['bash', TRAINER, CITY, WEAK, '--gpu', str(gpu), attempt, FEATURES], gpu=gpu)
        except GpuUnavailable:
            continue
        break
    sft, terminal, _ = complete_fit(host, WEAK, attempt)
    for _, eval_gpu in idle((host,)):
        try:
            run_owned(host, f'{PREFIX}_{attempt}_val',
                      ['bash', VALIDATOR, '--infer-only', CITY, WEAK, sft, terminal, '--gpu', str(eval_gpu), attempt],
                      gpu=eval_gpu)
        except GpuUnavailable:
            continue
        break
    if not inference_ready(host, WEAK, attempt):
        raise RuntimeError('Weak-label arm lacks full frozen E4 predictions')
    return score(host, WEAK, attempt)


def score(host, arm, attempt):
    for task in TASKS:
        if host == BACKUP:
            current = prediction(arm, task, attempt)
            script = Path(__file__).with_name('transfer_stage2_portable_val.py')
            r = json.loads(subprocess.check_output([sys.executable, str(script), '--protocol', 'e4',
                                                   '--inference-run', current], text=True))
            if (r['status'], r['city'], r['arm'], r['task'], r['inference']) != (
                    'verified', CITY, arm, task, current):
                raise ValueError('Only this registered E4 prediction manifest may be transferred')
    complete = {}
    for task in TASKS:
        directory = score_path(arm, task, attempt)
        source = prediction(arm, task, attempt)
        sha = digest(PRIMARY, source + '/run.json')
        if not exists(PRIMARY, directory):
            run_owned(PRIMARY, Path(directory).name, [*CPU, '-m', 'htp_reproduction.stage3_e4_pilot10_eval',
                '--operation', 'score', '--arm', arm, '--task', task, '--packet', PACKET, '--packet-sha256', PACKET_SHA,
                '--predictions', source, '--predictions-sha256', sha, '--output', directory])
        read_expected(PRIMARY, directory + '/run.json', status='completed', operation='score', city=CITY,
                      variant='E3-c', arm=arm, task=task, requested=2422, packet_sha256=PACKET_SHA,
                      seed=42, test_dispatch_allowed=False, type_evaluation_allowed=False)
        complete[task] = (directory, digest(PRIMARY, f'{directory}/run.json'))
    return complete


def compare(scores):
    args = []
    for arm, tasks in scores.items():
        for task, (path, sha) in tasks.items():
            name = f'--{arm}-{task}'.replace('_', '-')
            args.extend((name, path, name + '-sha256', sha))
    output = f'artifacts/diagnostics/{PREFIX}_e3c_comparison_seed42_20261122_workflow_attempt1.json'
    if not exists(PRIMARY, output):
        run_owned(PRIMARY, Path(output).stem, [*CPU, '-m', 'htp_reproduction.stage3_e4_pilot10_compare',
                                             *args, '--output', output])
    read_expected(PRIMARY, output, status='completed', city=CITY, packet_sha256=PACKET_SHA,
                  seed=42, test_dispatch_allowed=False)
    print(f'Completed {output} {digest(PRIMARY, output)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    ready()
    if args.check:
        return
    for host in (PRIMARY, BACKUP):
        sft, terminal = student(WEAK, f'{host}_e3c_weak_workflow_attempt1')
        if any(exists(host, p) for p in (sft, terminal)):
            raise RuntimeError('A weak-label attempt already exists; inspect it before launching another')
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {arm: pool.submit(legacy, arm) for arm in EXISTING}
        tasks[WEAK] = pool.submit(weak)
        compare({arm: job.result() for arm, job in tasks.items()})


if __name__ == '__main__':
    main()
