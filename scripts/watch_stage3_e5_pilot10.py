#!/usr/bin/env python3
"""Schedule E5 rules and exact E3-c road baselines through formal VAL."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
import sys

from watch_e2_chengdu_raw import call, exists
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import GpuUnavailable, digest, read_expected, run_owned as launch_owned

RULE = 'scripts/run_stage3_e5_pilot10_arm_4090s.sh'
BASELINE = 'scripts/run_stage3_e5_baseline_val_4090s.sh'
PREPARE_GAP60 = 'scripts/prepare_stage3_e5_gap60_val_4090s.sh'
CITIES = ('chengdu', 'porto')
TASKS = ('given_route', 'destination')
ATTEMPT = '20261122_workflow_attempt1'
GAP60 = 'rule_gap60s'
ROAD = 'road_only'


def run_owned(host, tag, command, *, gpu=None):
    try:
        return launch_owned(host, tag, command, gpu=gpu)
    except GpuUnavailable:
        raise
    except RuntimeError as error:
        prefix = f"{host} {tag} failed, see "
        match = re.fullmatch(r"stage3_(chengdu|porto)_e5_[a-z0-9_]+_(sft|infer)", tag)
        if gpu is None or not match or not str(error).startswith(prefix):
            raise
        log = str(error)[len(prefix):]
        if not re.fullmatch(rf"artifacts/logs/{re.escape(tag)}\.launcher\.[A-Za-z0-9]+\.log", log):
            raise
        if call(host, "cat", log + ".exit") != "1":
            raise
        if not re.fullmatch(r"RuntimeError: GPU no longer idle; refusing CUDA allocation: \(\d+, \d+\)",
                            call(host, "tail", "-n", "1", log)):
            raise
        city, phase = match.groups()
        name = tag.removesuffix("_" + phase)
        if phase == "sft":
            outputs = [f"artifacts/checks/{name}_engineering",
                       f"artifacts/runs/{city}/{name}_sft",
                       f"artifacts/checks/{name}_sft_terminal.json"]
        else:
            inference = name if f"_e5_{ROAD}_" in name else name + "_val"
            outputs = [f"artifacts/inference/{inference}"]
        outputs += [f"artifacts/logs/{Path(path).name}.log" for path in tuple(outputs)]
        if any(exists(host, output) for output in outputs):
            raise
        raise GpuUnavailable(f"{host}: GPU {gpu} reoccupied before E5 created outputs for {tag}; {log}") from None


def stem(city, layout, task):
    return f'stage3_{city}_e5_{layout}_pilot10_{task}'


def tag(city, layout, task, host=PRIMARY):
    suffix = '_reuse_e3c' if layout == ROAD else ''
    return f'{stem(city, layout, task)}{suffix}_math_{host}_seed42_{ATTEMPT}'


@lru_cache(maxsize=len(CITIES))
def baseline_assets(city):
    name = stem(city, ROAD, 'given_route')
    receipt = f'artifacts/checks/{name}_baseline_adapter_check_seed42_20261122_attempt1/run.json'
    record = read_expected(PRIMARY, receipt, kind='stage3_e5_pilot10_val', status='completed',
                           mode='adapter_check', city=city, layout=ROAD, task='given_route',
                           validation_model_calls=0, seed=42, test_dispatch_allowed=False)
    fit, terminal = record['sft_run'], record['terminal']
    if (digest(PRIMARY, f'{fit}/run.json') != record['sft_sha256']
            or digest(PRIMARY, terminal) != record['terminal_sha256']):
        raise ValueError(f'{city}: exact previously restored baseline assets changed')
    return fit, terminal


def invocation(city, layout, task, phase, gpu, host=PRIMARY):
    if layout == ROAD:
        fit, terminal = baseline_assets(city)
        return ['env', f'E5_BASELINE_HOST={host}', 'bash', BASELINE, phase, city, task, fit, terminal, str(gpu), ATTEMPT]
    return ['env', f'E5_RULE_HOST={host}', 'bash', RULE, phase, city, layout, task, str(gpu), ATTEMPT]


def scope(city, layout, task):
    return dict(city=city, layout=layout, task=task, seed=42, test_dispatch_allowed=False)


def check_arm(city, layout, task, host=PRIMARY):
    print(call(host, *invocation(city, layout, task, '--check', 0, host)), flush=True)


def ready_baseline(city):
    name = stem(city, ROAD, 'given_route')
    path = f'artifacts/checks/{name}_baseline_adapter_check_seed42_20261122_3090s_attempt1/run.json'
    fit, terminal = baseline_assets(city)
    read_expected(BACKUP, path, kind='stage3_e5_pilot10_val', status='completed', mode='adapter_check',
                  task='given_route', layout=ROAD, city=city, seed=42, test_dispatch_allowed=False,
                  validation_model_calls=0, synthetic_cache_probe_tokens=7,
                  sft_sha256=digest(PRIMARY, f'{fit}/run.json'), terminal_sha256=digest(PRIMARY, terminal))
    if digest(PRIMARY, BASELINE) != digest(BACKUP, BASELINE):
        raise ValueError('E5 baseline phase launchers differ across hosts')
    check_arm(city, ROAD, 'given_route', BACKUP)


@lru_cache(maxsize=4)
def require_ready_gap60(city, task, host, input_path):
    read_expected(host, input_path, status='completed', mode='preflight',
                  **scope(city, GAP60, task))
    check_arm(city, GAP60, task, host)
    return host


def allowed(city, layout, task, *, gap60_backup=False):
    if layout != GAP60:
        return (PRIMARY,)
    receipt = f'artifacts/checks/{stem(city, layout, task)}_val_input_preflight_seed42_20261122_attempt1/run.json'
    hosts = HOSTS if gap60_backup else (PRIMARY,)
    eligible = []
    for host in hosts:
        if not exists(host, receipt):
            continue
        record = read_expected(host, receipt, **scope(city, layout, task))
        if record['status'] in ('running', 'failed'):
            continue
        eligible.append(require_ready_gap60(city, task, host, receipt))
    return tuple(eligible)


def execute(city, layout, task, phase, host, gpu):
    name = tag(city, layout, task, host)
    print(f'{host} GPU {gpu} {city}/{layout}/{task} {phase}', flush=True)
    run_owned(host, f'{name}_{phase}', invocation(city, layout, task, f'--{phase}-only', gpu, host), gpu=gpu)
    if phase == 'sft':
        read_expected(host, f'artifacts/checks/{name}_sft_terminal.json', status='passed',
                      **scope(city, layout, task))
        return host
    inference = f'artifacts/inference/{name}{"_val" if layout != ROAD else ""}'
    manifest = read_expected(host, f'{inference}/run.json', status='completed', mode='infer',
                             split='validation', **scope(city, layout, task))
    if manifest['max_new_tokens'] != (1024 if task == 'given_route' else 1):
        raise ValueError('Inference token budget differs from the frozen E5 comparison')
    return inference


def score(key, completed):
    city, layout, task = key
    host, inference = completed[key]
    name = tag(*key, host)
    if host == BACKUP and layout == ROAD:
        transfer = Path(__file__).with_name('transfer_stage2_portable_val.py')
        receipt = json.loads(subprocess.check_output([sys.executable, str(transfer),
                              '--protocol', 'e5-baseline', '--inference-run', inference], text=True))
        if (receipt['status'], receipt['city'], receipt['inference']) != ('verified', city, inference):
            raise ValueError('Unexpected transferred E5 baseline evidence')
    score_host = PRIMARY if layout == ROAD else host
    run_owned(score_host, f'{name}_score', invocation(*key, '--score-only', 0, host))
    score_dir = f'artifacts/diagnostics/{name}{"_val" if layout != ROAD else ""}_score'
    receipt = read_expected(score_host, f'{score_dir}/run.json', status='completed',
                            mode='score', split='validation', **scope(*key))
    if receipt['inference_sha256'] != digest(score_host, f'{inference}/run.json'):
        raise ValueError('E5 scores must bind the completed formal inference')
    if city == 'porto' and layout == 'rule_gap0s':
        workpoint = f'artifacts/diagnostics/stage3_porto_e5_equivalent_rules_pilot10_{task}_seed42_{ATTEMPT}.json'
        read_expected(score_host, workpoint, status='completed', task=task, test_dispatch_allowed=False)
    print(f'{city}/{layout}/{task}: {score_host}:{score_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--backup-baselines', action='store_true')
    parser.add_argument('--gap60-backup', action='store_true',
                        help='Permit certified gap60 runs on 3090s once each task is ready')
    args = parser.parse_args()
    rules = {'chengdu': ('rule_gap0s', 'rule_gap15s', 'rule_gap30s'), 'porto': ('rule_gap0s',)}
    ready = [(city, layout, task) for city in CITIES for layout in rules[city] for task in TASKS]
    baselines = [(city, ROAD, 'given_route') for city in CITIES]
    future = [(city, GAP60, task) for city in CITIES for task in TASKS]
    for arm in baselines + ready:
        check_arm(*arm)
    for city in CITIES:
        print(call(PRIMARY, 'bash', PREPARE_GAP60, '--check', city), flush=True)
    if args.backup_baselines:
        for city in CITIES:
            ready_baseline(city)
    if args.gap60_backup:
        for launcher in (RULE, PREPARE_GAP60):
            if digest(PRIMARY, launcher) != digest(BACKUP, launcher):
                raise ValueError(f'E5 backup launcher differs: {launcher}')
        for city in CITIES:
            print(call(BACKUP, 'bash', PREPARE_GAP60, '--check', '--given-route-only', city), flush=True)
    if not args.check:
        groups = {key: [key] for key in baselines + ready + future}
        eligible = lambda city, layout, task: allowed(city, layout, task, gap60_backup=args.gap60_backup)
        monitor(groups, execute, score, 'E5', eligible_hosts=eligible,
                trained_hosts=dict.fromkeys(baselines, HOSTS if args.backup_baselines else PRIMARY))


if __name__ == '__main__':
    main()
