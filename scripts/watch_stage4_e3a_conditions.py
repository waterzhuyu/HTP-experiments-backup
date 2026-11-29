#!/usr/bin/env python3
"""Use each completed 1:1 H4 adapter for its two registered condition experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from watch_e2_chengdu_raw import call
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import digest, read_expected, run_owned

LAUNCHER = 'scripts/run_stage4_pilot10_condition_4090s.sh'
CITIES = {'chengdu': (2605, 1616), 'porto': (2422, 1606)}
TASKS = ('given_route', 'origin_destination')
TRAIN_ARM = 'joint_1_1'
ATTEMPT = '20261122_workflow_attempt1'


def train_stem(city, attempt):
    return f"stage4_{city}_e3a_pilot10_{TRAIN_ARM}_{attempt}"


def command(city, task, phase, gpu, attempt):
    return ["bash", LAUNCHER, phase, city, "E3-a", task, TRAIN_ARM, str(gpu), attempt, ATTEMPT]


def terminal_attempts(city, host):
    prefix = f"20261122_{host}_workflow_attempt"
    pattern = train_stem(city, prefix)
    names = call(host, "find", "artifacts/checks", "-maxdepth", "1", "-type", "f",
                 "-name", pattern + "*_sft_terminal.json", "-printf", "%f\n")
    match = re.compile(re.escape(pattern) + r"([1-9][0-9]*)_sft_terminal\.json")
    indices = sorted(int(m[1]) for name in names.splitlines() if (m := match.fullmatch(name)))
    return [prefix + str(index) for index in indices]


def preflight():
    if digest(PRIMARY, LAUNCHER) != digest(BACKUP, LAUNCHER):
        raise ValueError('Paired inference launchers must match between hosts')
    for city, (rows, _) in CITIES.items():
        receipts = []
        for host in HOSTS:
            path = f'artifacts/checks/stage4_{city}_e3a_condition_dispatch_preflight_{host}_seed42_20261122_attempt1.json'
            receipt = read_expected(host, path, kind='stage4_pilot10_e3a_condition_dispatch_preflight', status='passed',
                                    city=city, variant='E3-a', split='validation', seed=42, gpu_hours=0,
                                    validation_model_calls=0, test_dispatch_allowed=False, requests_per_arm=rows)
            if set(receipt['tasks']) != set(TASKS):
                raise ValueError('Expected both separate condition tasks')
            receipts.append(receipt)
            print(f'{host} {city}: {rows} requests per arm in both tasks, preflight {digest(host, path)}', flush=True)
        if any(receipts[0][key] != receipts[1][key] for key in ('plan_sha256', 'tasks')):
            raise ValueError(f'{city} CPU prompt budgets differ between hosts')


def trained_source(city):
    print(f"{city}: waiting for the independently verified default 1:1 H4 adapter", flush=True)
    scope = dict(city=city, variant="E3-a", arm=TRAIN_ARM, seed=42, test_dispatch_allowed=False)
    while True:
        for host in HOSTS:
            for attempt in terminal_attempts(city, host):
                stem = train_stem(city, attempt)
                terminal = f"artifacts/checks/{stem}_sft_terminal.json"
                proof = read_expected(host, terminal, kind="stage4_pilot10_joint_sft_terminal")
                if proof["status"] == "running":
                    continue
                if proof["status"] != "passed" or any(proof.get(k) != v for k, v in scope.items()):
                    raise ValueError(f"{host}: audited source adapter unavailable at {terminal}")
                fit = f"artifacts/runs/{city}/{stem}_sft/run.json"
                record = read_expected(host, fit, kind="stage4_pilot10_joint_sft_full",
                                       status="completed", optimizer_steps=CITIES[city][1], **scope)
                if digest(host, fit) != proof["sft_run_sha256"] or not record["gpu_hours"] > 0:
                    raise ValueError("The default joint fit differs from its independent terminal")
                if any(k in record["contract"] for k in ("continuous_inputs", "backbone_initialization",
                                                         "token_initialization")):
                    raise ValueError("Condition comparison requires the default discrete fit")
                for task in TASKS:
                    print(call(host, *command(city, task, "--check", 0, attempt)), flush=True)
                return host, attempt
        time.sleep(45)


def execute(city, task, phase, host, gpu, *, attempt):
    if phase != 'infer':
        raise ValueError('The condition experiment must reuse the already trained adapter')
    stem = f'{train_stem(city, attempt)}_condition_{task}_{ATTEMPT}'
    run_owned(host, stem, command(city, task, '--infer-only', gpu, attempt), gpu=gpu)
    inference = f'artifacts/inference/{stem}'
    read_expected(host, f'{inference}/run.json', status='completed', city=city, task=task,
                  variant='E3-a', seed=42, split='validation', sft_arm=TRAIN_ARM,
                  requested_per_arm=CITIES[city][0], test_dispatch_allowed=False)
    return inference


def score(key, completed, *, attempt):
    city, task = key
    host, inference = completed[key]
    if host == BACKUP:
        tool = Path(__file__).with_name('transfer_stage2_portable_val.py')
        receipt = json.loads(subprocess.check_output([sys.executable, str(tool), '--protocol', 'h4-condition',
                                                       '--inference-run', inference], text=True))
        if (receipt['status'], receipt['city'], receipt['task'], receipt['inference']) != ('verified', city, task, inference):
            raise ValueError('Unexpected paired condition prediction transfer')
    stem = Path(inference).name
    run_owned(PRIMARY, f'{stem}_cpu_score', command(city, task, '--score-only', 0, attempt))
    output = f'artifacts/diagnostics/{stem}_scored/run.json'
    read_expected(PRIMARY, output, kind='stage4_pilot10_condition_shuffle_score', status='completed',
                  city=city, task=task, variant='E3-a', sft_arm=TRAIN_ARM,
                  requested_per_arm=CITIES[city][0], test_dispatch_allowed=False)
    print(f'{city}/{task}: {output}', flush=True)


def city_workflow(city):
    host, attempt = trained_source(city)
    keys = [(city, task) for task in TASKS]
    monitor({key: [key] for key in keys}, partial(execute, attempt=attempt), partial(score, attempt=attempt),
            f'{city} H4 conditions',
            trained_hosts=dict.fromkeys(keys, host))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    preflight()
    if not args.check:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(city_workflow, city) for city in CITIES]
            for job in jobs:
                job.result()


if __name__ == '__main__':
    main()
