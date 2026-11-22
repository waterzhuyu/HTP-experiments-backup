#!/usr/bin/env python3
"""Dispatch the two frozen E3-prime city pairs to verified idle GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from watch_e2_chengdu_raw import RUN, call, exists, observe
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status


LAUNCHER = "scripts/run_stage3_e3prime_pilot10_pair.sh"
LAUNCHER_SHA = "306de1555ae9222a3115463d613e35dbce1fb9fb4947fef9d2b3c159d73ead82"
CITIES = {"chengdu": (51653, 2605), "porto": (51377, 2422)}
READINESS = {
    PRIMARY: ("artifacts/checks/stage3_e3prime_e3a_pilot10_primary_readiness_seed42_20261122_attempt1.json",
              "217d1b6aa74eb291972a042e24164bb669351f4eeeed3a2c335945e576e2c497"),
    BACKUP: ("artifacts/checks/stage3_e3prime_e3a_pilot10_backup_readiness_seed42_20261122_attempt3.json",
             "0f9e1cf8deb8392117240de00f725424f97f227b6420a0455d48c9663431bd51"),
}


def digest(host, path):
    return call(host, "sha256sum", path).split()[0]


def paths(city, host):
    attempt = f"20261122_{host}_attempt1"
    stem = f"stage3_{city}_e3prime_e3a"
    return attempt, (
        f"artifacts/runs/{city}/{stem}_absolute_pilot10_seed42_{attempt}",
        f"artifacts/runs/{city}/{stem}_relative_pilot10_seed42_{attempt}",
        f"artifacts/diagnostics/{stem}_paired_evaluation_pilot10_seed42_{attempt}",
    )


def verify_host(host):
    ready, sha = READINESS[host]
    if digest(host, ready) != sha or digest(host, LAUNCHER) != LAUNCHER_SHA:
        raise ValueError(f"Different E3-prime launcher or CPU readiness certificate on {host}")
    r = json.loads(call(host, "cat", ready))
    if (r["status"] != "passed" or r["seed"] != 42 or r["test_dispatch_allowed"] is not False
            or set(r["cities"]) != set(CITIES)):
        raise ValueError(f"Frozen two-city CPU readiness required on {host}")
    for city, (train, val) in CITIES.items():
        c = r["cities"][city]
        if c["status"] != "passed" or (c["train"], c["validation"]) != (train, val):
            raise ValueError(f"Unexpected E3-prime TRAIN / VAL scope for {city} on {host}")
        attempt, outputs = paths(city, host)
        if any(exists(host, path) for path in outputs):
            raise RuntimeError(f"Existing E3-prime attempt must be observed before dispatch: {host} {city}")
        print(call(host, "bash", LAUNCHER, "--check", city, "0", attempt), flush=True)


def start_city(city, host, gpu):
    attempt, (_, _, output) = paths(city, host)
    tag = Path(output).name
    job = call(host, "bash", "-c", RUN, "bash", tag, "bash", LAUNCHER, city, str(gpu), attempt).splitlines()
    if len(job) != 4:
        raise RuntimeError(f"Cannot authenticate launch receipt for {host} {city}: {job}")
    print(f"{city} paired training assigned to {host} GPU {gpu}, PID {job[0]}/{job[1]}, log {job[2]}", flush=True)
    return job


def verify_result(city, host):
    _, (absolute, relative, output) = paths(city, host)
    r = json.loads(call(host, "cat", f"{output}/run.json"))
    if (r["status"] != "completed" or r["engineering_only"] is not False
            or r["city"] != city or r["variant"] != "E3-a"
            or r["formal_hypothesis_result"] is not True or r["test_dispatch_allowed"] is not False):
        raise ValueError(f"Expected production E3-prime paired evaluation: {output}")
    for arm, source in (("absolute", absolute), ("relative", relative)):
        if r["certified_training_modes"][arm]["run_sha256"] != digest(host, f"{source}/run.json"):
            raise ValueError("E3-prime result does not bind its own paired checkpoint")
    print(f"{host} {city} paired results: {output}, SHA-256 {digest(host, f'{output}/run.json')}", flush=True)


def monitor():
    pending = list(CITIES)
    active = {}
    failures = []
    last = None
    with ThreadPoolExecutor(max_workers=len(CITIES)) as observers:
        while pending or active:
            for city, (host, gpu, job, future) in list(active.items()):
                if future.done():
                    try:
                        result = future.result()
                        if result != 0:
                            raise RuntimeError(f"Failed {host} {city} pair ({result}), evidence in {job[2]}")
                        verify_result(city, host)
                    except Exception as error:
                        print(str(error), flush=True)
                        failures.append(str(error))
                    del active[city]
            if pending:
                free = {host: status(host)["idle"] for host in (PRIMARY, BACKUP)}
                reserved = {(host, gpu) for host, gpu, _, _ in active.values()}
                available = [(host, gpu) for host, gpus in free.items() for gpu in gpus
                             if (host, gpu) not in reserved]
                if free != last:
                    print(f"Available GPUs for E3-prime: {free}", flush=True)
                    last = free
                for host, gpu in available:
                    if not pending:
                        break
                    city = pending.pop(0)
                    job = start_city(city, host, gpu)
                    active[city] = (host, gpu, job, observers.submit(observe, host, job))
            if pending or active:
                time.sleep(45)
    if failures:
        raise RuntimeError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for host in (PRIMARY, BACKUP):
        verify_host(host)
    if not args.check:
        monitor()


if __name__ == "__main__":
    main()
