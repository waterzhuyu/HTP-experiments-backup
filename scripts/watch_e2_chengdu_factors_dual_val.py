#!/usr/bin/env python3
"""Continue the certified Chengdu factor model's two VALs on either idle host."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from watch_e2_chengdu_raw import call, exists, launch
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, ssh, status


STEM = "stage3_e2_chengdu_factors_qwen_math_4090s_seed42_20261122_attempt1"
SFT = f"artifacts/runs/chengdu/{STEM}_sft"
SFT_SHA = "ca42fa17ee27c2db1d61867ca1a4aa477006ea1f8d9bcd54a0282c4a8897f2a9"
TERMINAL = f"artifacts/checks/{STEM}_sft_terminal.json"
TERMINAL_SHA = "c93b22343821691ffb3746751b6333f8a624a85e2e18a61249660b297194dd04"
READY = "artifacts/checks/stage3_e2_chengdu_factors_backup_val_ready_seed42_20261122_attempt1.json"
READY_SHA = "e05fcb03160d611aff773d5a714d1739b3cd1d91cecf2223387d817f385e0e67"
TARGETS = {"porto": 2422, "chengdu": 2605}

RETIRE = r"""
set -euo pipefail
pid=$1
start=$2
proc=/proc/$pid
expected="scripts/wait_e2_chengdu_factor_val.sh 4120266 1190441990"
matches() {
    local stat
    stat=$(cat "$proc/stat" 2>/dev/null) || return 1
    read -ra fields <<< "${stat##*) }"
    [[ "${fields[19]:-}" == "$start" && "${fields[0]:-}" != Z ]] || return 1
    [[ "$(tr '\0' ' ' < "$proc/cmdline")" == "bash $expected " ]]
}
matches
kill -STOP "$pid"
trap 'kill -CONT "$pid" 2>/dev/null || true' EXIT
stopped=false
for retry in {1..10}; do
    matches
    if [[ ${fields[0]} == T ]]; then stopped=true; break; fi
    sleep .1
done
[[ "$stopped" == true ]]
shopt -s nullglob
for path in artifacts/{inference,diagnostics}/stage3_e2_chengdu_factors_qwen_math_4090s_seed42_20261122_attempt1*resume_attempt1 \
            artifacts/logs/stage3_e2_chengdu_factors_qwen_math_4090s_seed42_20261122_attempt1*resume_attempt1.log; do
    printf 'Existing continuation artifact, leaving old watcher in charge: %s\n' "$path" >&2
    exit 3
done
for child in $(pgrep -P "$pid" || true); do
    action=$(cat "/proc/$child/comm" 2>/dev/null || true)
    [[ -z "$action" || "$action" == sleep ]] || {
        printf 'Active child, leaving old watcher in charge: %s %s\n' "$child" "$action" >&2
        exit 3
    }
done
kill -TERM "$pid"
echo retired
"""


def digest(host, file):
    return call(host, "sha256sum", file).split()[0]


def check_sources():
    for host in (PRIMARY, BACKUP):
        if digest(host, TERMINAL) != TERMINAL_SHA or digest(host, f"{SFT}/run.json") != SFT_SHA:
            raise ValueError(f"{host} cannot authenticate the original Chengdu factor model")
        print(f"{host} original factor SFT authenticated; idle GPUs {status(host)['idle']}", flush=True)
    if digest(BACKUP, READY) != READY_SHA:
        raise ValueError("Expected the exact backup CPU readiness certificate")
    ready = json.loads(call(BACKUP, "cat", READY))
    if (ready["status"] != "passed" or ready["sft_sha256"] != SFT_SHA or ready["terminal_sha256"] != TERMINAL_SHA
            or any(ready[city]["requested"] != n for city, n in TARGETS.items())):
        raise ValueError("Backup readiness scope differs from the two frozen VALs")


def paths(target):
    return (f"artifacts/inference/{STEM}_{target}_val_resume_attempt1",
            f"artifacts/diagnostics/{STEM}_{target}_score_resume_attempt1")


def wait_inference(target, predictions):
    tag = Path(predictions).name
    last = None
    while True:
        current = {host: status(host)["idle"] for host in (PRIMARY, BACKUP)}
        if current != last:
            print(f"{target}: available GPUs {current}", flush=True)
            last = current
        for host in (PRIMARY, BACKUP):
            if not current[host]:
                continue
            if launch(host, tag, ["infer", "factors", SFT, TERMINAL, target, predictions],
                      [predictions, f"artifacts/logs/{tag}.log"]):
                return host
        time.sleep(45)


def score_target(target, predictions, score):
    original = f"artifacts/diagnostics/{STEM}_{target}_score/run.json"
    for file in (original, f"{score}/run.json"):
        if exists(PRIMARY, file):
            record = json.loads(call(PRIMARY, "cat", file))
            if record["status"] == "completed":
                actual = record.get("contract", record)
                if (record["operation"] != "score" or record["seed"] != 42
                        or record["test_dispatch_allowed"] is not False
                        or actual.get("target_domain", actual.get("domain")) != target
                        or actual["representation"] != "factors" or actual["requested"] != TARGETS[target]):
                    raise RuntimeError(f"Unexpected E2 score scope: {file}")
                print(f"{target}: completed approved score {file}", flush=True)
                return
            if file != original:
                raise RuntimeError(f"Existing retry score requires inspection: {file}")
    for host in (PRIMARY, BACKUP):
        manifest = f"{predictions}/run.json"
        if exists(host, manifest):
            record = json.loads(call(host, "cat", manifest))
            if record["status"] != "completed":
                raise RuntimeError(f"Observe the existing {host} retry before launching again: {manifest}")
            break
    else:
        old = f"artifacts/inference/{STEM}_{target}_val"
        if exists(PRIMARY, f"{old}/run.json") and json.loads(call(PRIMARY, "cat", f"{old}/run.json"))["status"] == "completed":
            host, predictions = PRIMARY, old
        else:
            host = wait_inference(target, predictions)
    if host == BACKUP:
        transfer = Path(__file__).with_name("transfer_stage2_portable_val.py")
        report = subprocess.check_output([sys.executable, str(transfer), "--protocol", "e2",
                                          "--inference-run", predictions], text=True)
        receipt = json.loads(report)
        if (receipt["status"] != "verified" or receipt["inference"] != predictions
                or receipt["target"] != target or receipt["representation"] != "factors"
                or receipt["sft_verification_sha256"] != TERMINAL_SHA):
            raise RuntimeError("Unexpected completed E2 factor transfer receipt")
        print(f"{target}: verified backup predictions {receipt['inference_sha256']}", flush=True)
    subprocess.run(ssh(PRIMARY, "bash", "scripts/score_stage3_e2_chengdu_pilot10_val.sh",
                       target, "factors", predictions, score), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    exclusive = parser.add_mutually_exclusive_group(required=True)
    exclusive.add_argument("--check", action="store_true")
    exclusive.add_argument("--replace-primary", nargs=2, metavar=("PID", "STARTTICKS"))
    args = parser.parse_args()
    check_sources()
    if args.check:
        return
    if any(not re.fullmatch(r"[0-9]+", x) for x in args.replace_primary):
        parser.error("Use the exact primary waiter PID and start ticks")
    outcome = call(PRIMARY, "bash", "-c", RETIRE, "bash", *args.replace_primary)
    if outcome != "retired":
        raise RuntimeError("Primary waiting-only handoff could not be authenticated")
    print(f"Replaced verified idle primary waiter {args.replace_primary[0]}", flush=True)
    for target in TARGETS:
        score_target(target, *paths(target))


if __name__ == "__main__":
    main()
