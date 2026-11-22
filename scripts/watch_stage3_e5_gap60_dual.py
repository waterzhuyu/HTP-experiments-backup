#!/usr/bin/env python3
"""Run the two certified E5 gap60 fits on idle GPUs and prepare both VAL tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from transfer_stage2_portable_val import REMOTE_CHECKS
from watch_e2_chengdu_raw import call, exists
from watch_e2_porto_west_raw_east import inventory, transfer
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, ssh, status
from watch_stage3_equant_pilot10 import GpuUnavailable, digest, read_expected, run_owned


CITIES = ('chengdu', 'porto')
PRIMARY_GPUS = {'chengdu': (0, 2, 5), 'porto': (1, 4, 6)}
HOSTS = (PRIMARY, BACKUP)
BACKUP_BASE = '4443805bf424547017c7b61c0a2b34334237b3b9'
LAUNCHER = 'scripts/run_stage3_e5_gap60_native_4090s.sh'
PREPARE = 'scripts/prepare_stage3_e5_gap60_val_4090s.sh'
OLD = 'scripts/wait_stage3_e5_gap60_fit_4090s.sh'
LAYOUT = 'rule_gap60s'
ARCHIVE_LIMIT = 768 * 1024 * 1024

ARCHIVE = REMOTE_CHECKS + r"""
folder = Path(sys.argv[1])
city = sys.argv[2]
manifest = folder / 'run.json'
run = json.loads(regular(manifest).read_bytes())
expected = dict(kind='stage3_e5_pilot10_tokenizer_training', status='completed', city=city,
                layout='rule_gap60s', seed=42, epochs=100, test_dispatch_allowed=False)
if (any(run.get(k) != v for k, v in expected.items())
        or run['output'] != str(root / folder) or run['optimizer_steps'] != 2600
        or run.get('latest_checkpoint') != str(root / folder / 'checkpoints/epoch_100')):
    raise ValueError('Only the exact complete 100-epoch independent gap60 run may be moved')
files = {str(folder/'epochs.jsonl'): digest(regular(folder/'epochs.jsonl'))}
for epoch in range(1, 101):
    slot = folder / f'checkpoints/epoch_{epoch:03d}'
    entry = regular(slot / 'complete.json')
    row = json.loads(entry.read_bytes())
    state = regular(slot / 'training.pt')
    if row['epoch'] != epoch or digest(state) != row['checkpoint_sha256']:
        raise ValueError('Sealed checkpoint slot differs')
    files[str(slot / 'complete.json')] = digest(entry)
    files[str(slot / 'training.pt')] = row['checkpoint_sha256']
state = folder / 'model.pt'
if digest(regular(state)) != run['checkpoint_sha256']:
    raise ValueError('Sealed final model differs')
files[str(state)] = run['checkpoint_sha256']
print(json.dumps(dict(files=files, sizes={name: regular(name).stat().st_size for name in files},
                      manifest_sha256=digest(regular(manifest)), revision=run['git_revision'])))
"""
MISSING = REMOTE_CHECKS + r"""
paths = json.loads(sys.argv[1])
missing = {}
for name, sha in paths.items():
    p = root / name
    if not p.exists():
        missing[name] = sha
    elif digest(regular(name)) != sha:
        raise ValueError('Existing gap60 archive differs at '+name)
print(json.dumps(missing))
"""
GPU = r"""
set -euo pipefail
city=$1
gpu=$2
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run --frozen python -c '
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved

try:
    idle_unreserved(int(sys.argv[1]))
except RuntimeError as error:
    if str(error).startswith("GPU no longer idle;"):
        sys.exit(75)
    raise
' "$gpu"
journal=$(mktemp /tmp/htp-gap60-launch.XXXXXXXX)
trap 'rm -f -- "$journal"' EXIT
exitcode=0
bash scripts/run_stage3_e5_gap60_native_4090s.sh "$city" "$gpu" attempt1 >"$journal" 2>&1 || exitcode=$?
if [[ $exitcode == 3 ]] && grep -Fxq "GPU $gpu is occupied. No run started." "$journal"; then exit 75; fi
cat "$journal"
exit "$exitcode"
"""
RETIRE = r"""
import os
from pathlib import Path
import signal
import sys
import time

launcher, *rows = sys.argv[1:]
jobs = list(zip(*(iter(rows),)*6, strict=True))

def exact(job):
    city, pid, tick, slots, fit, log = job
    proc = Path('/proc') / pid
    stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    cmd = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    if stat[19] != tick or stat[0] == 'Z' or cmd != ['bash', launcher, city, slots]:
        raise ValueError(f'Old watcher identity changed: {city} {pid}')
    if Path(fit).exists() or Path(log).exists():
        raise ValueError(f'The old {city} path has an active or historical producer')
    return proc, stat[0]

stopped = []
try:
    for job in jobs:
        exact(job)
        pid = int(job[1])
        os.kill(pid, signal.SIGSTOP)
        stopped.append(pid)
    for job in jobs:
        for _ in range(20):
            proc, state = exact(job)
            if state == 'T':
                break
            time.sleep(.1)
        if state != 'T':
            raise RuntimeError(f'Could not stop the waiting owner: {proc}')
        children = (proc / 'task' / job[1] / 'children').read_text().split()
        for child in children:
            name = Path('/proc') / child / 'comm'
            if name.exists() and name.read_text().strip() != 'sleep':
                raise RuntimeError(f'The old waiter has a live non-sleep child: {child}')
    for pid in stopped:
        os.kill(pid, signal.SIGTERM)
    print('retired')
finally:
    for pid in stopped:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
"""
IMPORT = r"""
set -euo pipefail
bundle=$(mktemp /tmp/htp-gap60.XXXXXXXX)
trap 'rm -f -- "$bundle"' EXIT
cat > "$bundle"
git bundle verify "$bundle" >&2
flock artifacts/gpu_locks/e5_gap60_backup_git.lock git fetch "$bundle" "HEAD:refs/htp-evidence/e5-gap60-3090s"
git cat-file -e "$1^{commit}"
"""


def paths(city):
    stem = f'stage3_{city}_e5_{LAYOUT}_pilot10'
    name = f'{stem}_tokenizer_seed42_attempt1'
    return f'artifacts/runs/{city}/{name}', f'artifacts/logs/{name}.log'


def ready(city):
    stem = f'stage3_{city}_e5_{LAYOUT}_pilot10'
    path = f'artifacts/checks/{stem}_native_3090s_readiness_seed42_20261122_attempt1.json'
    source = f'artifacts/checks/{stem}_native_preflight_seed42_20261122_attempt1.json'
    proof = read_expected(BACKUP, path, kind='stage3_e5_gap60_backup_readiness', status='passed',
                         city=city, layout=LAYOUT, gpu_hours=0, seed=42, split='train',
                         actual_optimizer_updates=0, test_dispatch_allowed=False)
    if (proof['primary_preflight_sha256'] != digest(PRIMARY, source)
            or digest(BACKUP, LAUNCHER) != digest(PRIMARY, LAUNCHER)):
        raise ValueError('Gap60 producer inputs or launcher changed')
    for host in HOSTS:
        print(f'{host}: {call(host, "bash", LAUNCHER, "--check", city, "0", "attempt1")}', flush=True)
    print(f'{city} 3090s readiness {digest(BACKUP, path)} {path}', flush=True)


def retire(previous):
    arguments = [OLD]
    for city, pid, start in zip(CITIES, previous[::2], previous[1::2], strict=True):
        fit, log = paths(city)
        slots = ','.join(map(str, PRIMARY_GPUS[city]))
        arguments.extend((city, pid, start, slots, fit, log))
    if call(PRIMARY, 'python3', '-c', RETIRE, *arguments) != 'retired':
        raise RuntimeError('The old native gap60 waiters did not retire')


def put_revision(revision):
    if subprocess.run(ssh(PRIMARY, 'git', 'cat-file', '-e', f'{revision}^{{commit}}')).returncode == 0:
        return
    call(BACKUP, 'git', 'merge-base', '--is-ancestor', revision, 'HEAD')
    with subprocess.Popen(ssh(BACKUP, 'git', 'bundle', 'create', '-', 'HEAD', '^' + BACKUP_BASE),
                          stdout=subprocess.PIPE) as source:
        try:
            subprocess.run(ssh(PRIMARY, 'bash', '-c', IMPORT, 'bash', revision), stdin=source.stdout, check=True)
        finally:
            source.stdout.close()
        if source.wait():
            raise RuntimeError('Backup producer Git bundle did not complete')


def copy_fit(city, fit):
    plan = inventory(BACKUP, ARCHIVE, fit, city)
    put_revision(plan['revision'])
    missing = inventory(PRIMARY, MISSING, json.dumps(plan['files']))
    chunk, size = {}, 0
    for name, checksum in missing.items():
        bytes_needed = plan['sizes'][name]
        if chunk and size + bytes_needed > ARCHIVE_LIMIT:
            transfer(BACKUP, PRIMARY, {'files': chunk})
            print(f'{city}: verified {len(chunk)} native archive files', flush=True)
            chunk, size = {}, 0
        chunk[name] = checksum
        size += bytes_needed
    transfer(BACKUP, PRIMARY, {'files': chunk})
    transfer(BACKUP, PRIMARY, {'files': {fit + '/run.json': plan['manifest_sha256']}})
    if digest(PRIMARY, fit + '/run.json') != plan['manifest_sha256']:
        raise ValueError('Primary copy lacks the certified backup training manifest')


def continue_fit(city, host):
    fit, _ = paths(city)
    read_expected(host, fit + '/run.json', kind='stage3_e5_pilot10_tokenizer_training', status='completed',
                  layout=LAYOUT, city=city, seed=42, optimizer_steps=2600, test_dispatch_allowed=False)
    if host == BACKUP:
        copy_fit(city, fit)
    run_owned(PRIMARY, f'{city}_e5_gap60_postfit_release', ['bash', PREPARE, city])
    for task in ('given_route', 'destination'):
        path = f'artifacts/checks/stage3_{city}_e5_{LAYOUT}_pilot10_{task}_val_input_preflight_seed42_20261122_attempt1/run.json'
        read_expected(PRIMARY, path, kind='stage3_e5_pilot10_val', status='completed', mode='preflight',
                      layout=LAYOUT, city=city, task=task, seed=42, test_dispatch_allowed=False)
        print(f'{city}/{task} released {digest(PRIMARY, path)} {path}', flush=True)


def run(city, host, gpu):
    run_owned(host, f'{city}_e5_gap60_{host}_native', ['bash', '-c', GPU, 'bash', city, str(gpu)], gpu=gpu)
    continue_fit(city, host)

def dispatch():
    pending = list(CITIES)
    active = {}
    errors = []
    previous = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for city, (host, gpu, future) in list(active.items()):
                if not future.done():
                    continue
                del active[city]
                try:
                    future.result()
                except GpuUnavailable as error:
                    print(error, flush=True)
                    pending.append(city)
                except Exception as error:
                    print(error, flush=True)
                    errors.append(str(error))
            if pending:
                try:
                    idle = {host: status(host)['idle'] for host in HOSTS}
                except (OSError, subprocess.SubprocessError):
                    time.sleep(45)
                    continue
                if idle != previous:
                    print(f'E5 gap60 idle GPUs {idle}', flush=True)
                    previous = idle
                used = {(host, gpu) for host, gpu, _ in active.values()}
                for city in list(pending):
                    choices = [(host, gpu) for host in HOSTS for gpu in idle[host]
                               if (host, gpu) not in used
                               and (host == BACKUP or gpu in PRIMARY_GPUS[city])]
                    if choices:
                        host, gpu = choices[0]
                        pending.remove(city)
                        used.add((host, gpu))
                        active[city] = (host, gpu, pool.submit(run, city, host, gpu))
            if pending or active:
                time.sleep(45)
    if errors:
        raise RuntimeError('; '.join(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--replace-primary', nargs=4, metavar='PID_OR_START')
    action.add_argument('--continue-fit', nargs=2, metavar=('CITY', 'HOST'))
    args = p.parse_args()
    if args.continue_fit:
        city, host = args.continue_fit
        if city not in CITIES or host not in HOSTS:
            p.error('Specify a supported city and the host of its complete native fit')
        continue_fit(city, host)
        return
    for city in CITIES:
        ready(city)
    if args.check:
        return
    retire(args.replace_primary)
    dispatch()


if __name__ == '__main__':
    main()
