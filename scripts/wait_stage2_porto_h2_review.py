#!/usr/bin/env python3
"""Complete the two-city H2 review after the three Porto destination VAL arms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


DIAGNOSTICS = Path('artifacts/diagnostics')
BASE = DIAGNOSTICS / 'stage2_h2_primary_destination_gate_review_seed42_20261122_attempt2'
OUT = DIAGNOSTICS / 'stage2_h2_two_city_review_seed42_20261122_attempt1'
MODULE = 'htp_reproduction.stage2_pilot10_h2_review'
VARIANTS = ('a', 'b', 'c')


def state(layout, pid, start):
    path = DIAGNOSTICS / f'stage2_porto_e3{layout}_destination_pilot10_portable_score_seed42_attempt1'
    receipt = path / 'run.json'
    if receipt.is_file():
        raw = receipt.read_bytes()
        run = json.loads(raw)
        if run['status'] == 'completed':
            return path, hashlib.sha256(raw).hexdigest()
        if run['status'] == 'failed':
            raise RuntimeError(f'Porto E3-{layout} VAL score failed at {receipt}')
    if pid is None:
        return None
    proc = Path('/proc') / str(pid)
    try:
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        args = (proc / 'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        fields, args = [], []
    expected = [
        f'stage2_porto_e3{layout}_destination_pilot10_portable_math_4090s_seed42_sft_attempt1'.encode(),
        f'stage2_porto_e3{layout}_destination_pilot10_portable_math_4090s_seed42_sft_terminal_attempt1.json'.encode(),
    ]
    if not fields or fields[0] == 'Z' or fields[19] != start or not any(
            any(arg.endswith(name) for name in expected) for arg in args):
        if receipt.is_file() and json.loads(receipt.read_bytes())['status'] == 'completed':
            return path, hashlib.sha256(receipt.read_bytes()).hexdigest()
        raise RuntimeError(f'Porto E3-{layout} workflow exited without a completed score at {receipt}')
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    wait = p.add_mutually_exclusive_group(required=True)
    wait.add_argument('--producer', nargs=2, action='append', metavar=('PID', 'STARTTICKS'))
    wait.add_argument('--watch-queued', action='store_true',
                      help='Observe canonical score receipts across queued dispatch attempts')
    p.add_argument('--base-sha256', required=True)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    if args.watch_queued:
        producers = [(None, None)] * len(VARIANTS)
    else:
        producers = args.producer
        if len(producers) != len(VARIANTS) or any(not x.isdecimal() for row in producers for x in row):
            p.error('Supply the waiting processes for a, b and c in that order')
    raw = (BASE / 'run.json').read_bytes()
    review = json.loads(raw)
    cmd = review['command']
    if (hashlib.sha256(raw).hexdigest() != args.base_sha256 or review['status'] != 'completed'
            or review['all_destination_results_present'] is not False
            or cmd[:6] != ['uv', 'run', '--frozen', 'python', '-m', MODULE]
            or cmd[-2:] != ['--output', str(BASE)] or OUT.exists()):
        raise ValueError('Expected the pinned completed primary-city review and a new output')
    last = None
    while True:
        ready = [state(arm, pid, ticks) for arm, (pid, ticks) in zip(VARIANTS, producers, strict=True)]
        result = tuple(arm for arm, score in zip(VARIANTS, ready) if score is not None)
        if result != last:
            print('Completed Porto scores:', ', '.join(result) or 'waiting for all three', flush=True)
            last = result
        if args.check:
            return
        if all(ready):
            break
        time.sleep(45)
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise ValueError('H2 scoring requires the committed workspace')
    cmd = cmd[:-2]
    for arm, (path, sha) in zip(VARIANTS, ready):
        cmd += ['--destination', 'porto', 'E3-' + arm, str(path), sha]
    cmd += ['--output', str(OUT)]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    subprocess.run(['nice', '-n', '10', 'ionice', '-c', '3', *cmd], env=env, check=True)
    run = json.loads((OUT / 'run.json').read_bytes())
    if run['status'] != 'completed' or not run['all_destination_results_present']:
        raise RuntimeError('The two-city H2 review did not complete')
    print(OUT / 'run.json', flush=True)


if __name__ == '__main__':
    main()
