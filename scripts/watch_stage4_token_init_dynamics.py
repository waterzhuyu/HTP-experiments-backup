#!/usr/bin/env python3
"""Collect H4 RQ token initialization diagnostics after each certified production fit."""

import argparse
from pathlib import Path
import subprocess
import time

from watch_e2_chengdu_raw import call, exists
from watch_e2_porto_west_raw_east import transfer
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned
from watch_stage4_e3a_pilot10 import ATTEMPT, CITIES, JOINT, attempt_for, require_backup_controls, stem


SCHEMES = ('random', 'projected')
MODULE = 'htp_reproduction.stage4_pilot10_token_init_dynamics'
HOSTS = (PRIMARY, BACKUP)


def paths(city, scheme, host):
    name = stem(city, JOINT, f'{scheme}_tokens', attempt_for(host))
    return (f'artifacts/runs/{city}/{name}_sft',
            f'artifacts/checks/{name}_sft_terminal.json',
            f'artifacts/diagnostics/{name}_training_dynamics.json')


def completed_fit(city, scheme):
    found = []
    for host in HOSTS:
        sft, terminal, report = paths(city, scheme, host)
        if not exists(host, terminal):
            continue
        value = read_expected(host, terminal, city=city, variant='E3-a', arm=JOINT, seed=42,
                              test_dispatch_allowed=False, kind='stage4_pilot10_joint_sft_terminal')
        if value['status'] == 'failed':
            raise RuntimeError(f'{host} terminal verification failed at {terminal}')
        if value['status'] == 'passed':
            if (value.get('token_initialization', {}).get('scheme') != scheme
                    or value.get('sft_run_sha256') != digest(host, f'{sft}/run.json')):
                raise ValueError(f'{host} {terminal} differs from the queued initialization variant')
            found.append((host, sft, terminal, report))
    if len(found) > 1:
        raise ValueError(f'Two completed fits claim the same {city}/{scheme} arm')
    return found[0] if found else None


def arm_report(host, sft, terminal, report, city, scheme):
    if not exists(host, report):
        run_owned(host, Path(report).stem, [*CPU, '-m', MODULE, 'arm', '--scheme', scheme,
            '--sft', sft, '--sft-sha256', digest(host, f'{sft}/run.json'),
            '--terminal', terminal, '--terminal-sha256', digest(host, terminal), '--output', report])
    read_expected(host, report, kind='stage4_pilot10_token_init_training_dynamics', status='completed',
                  city=city, variant='E3-a', arm=JOINT, seed=42, scheme=scheme, test_dispatch_allowed=False,
                  terminal_sha256=digest(host, terminal))
    checksum = digest(host, report)
    if host == BACKUP:
        transfer(BACKUP, PRIMARY, {'files': {report: checksum}})
    return report, checksum


def pair(city, reports):
    filename = f'artifacts/diagnostics/stage4_{city}_e3a_pilot10_token_init_training_dynamics_seed42_{ATTEMPT}.json'
    if not exists(PRIMARY, filename):
        args = [item for name in SCHEMES for item in (f'--{name}', *reports[(city, name)])]
        run_owned(PRIMARY, Path(filename).stem, [*CPU, '-m', MODULE, 'pair', *args, '--output', filename])
    read_expected(PRIMARY, filename, status='completed', city=city,
                  kind='stage4_pilot10_token_init_dynamics_comparison', test_dispatch_allowed=False)
    print(f'{city}: {digest(PRIMARY, filename)} {filename}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    require_backup_controls()
    for host in HOSTS:
        call(host, *CPU, '-m', MODULE, '--help')
    fits = {(city, scheme): completed_fit(city, scheme) for city in CITIES for scheme in SCHEMES}
    waiting = {key for key, value in fits.items() if value is None}
    print(f'Initial training dynamics status. Waiting for certified SFTs {sorted(waiting)}', flush=True)
    if args.check:
        return
    reports, finished, failures = {}, set(), {}
    while len(finished) < len(CITIES):
        for city in CITIES:
            if city in finished:
                continue
            try:
                for scheme in SCHEMES:
                    key = (city, scheme)
                    if key in reports:
                        continue
                    source = completed_fit(city, scheme)
                    if source is not None:
                        reports[key] = arm_report(*source, city, scheme)
                if all((city, scheme) in reports for scheme in SCHEMES):
                    pair(city, reports)
                    finished.add(city)
            except (OSError, subprocess.SubprocessError):
                continue
            except (ValueError, RuntimeError) as error:
                failures[city] = str(error)
                print(f'{city}: {error}', flush=True)
                finished.add(city)
        if len(finished) < len(CITIES):
            time.sleep(60)
    if failures:
        raise RuntimeError(f'Training dynamics failed: {failures}')


if __name__ == '__main__':
    main()
