#!/usr/bin/env python3
"""Retry three immutable Porto VAL attempts that stopped before CUDA allocation."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

import watch_paired_gpu_workflow as queue
import watch_stage3_e_style_pilot10 as style
import watch_stage4_e3a_pilot10 as stage4
from watch_stage3_equant_pilot10 import GpuUnavailable, digest, read_expected, run_owned
from watch_e2_chengdu_raw import call, exists


STYLE_LOG = {
    "neutral": ("b40e8864a7c5da85031b02fc1e8cf20277e167af8e2ddacd707d1dcf0e0bc41a", "L5Abfxh6"),
    "style": ("5a24001d22bad3c4349cbf8aa372c0cda5f4f07dd704c42e7846ccd1d941de49", "6AGd8yOU"),
}
H4_BASE = "stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1"
H4_DIGEST = "fa23104e12face6c4d35b129abcfc788d3677af299d98d08a8f1674ed802fad5"
REFUSAL = re.compile(r"RuntimeError: GPU no longer idle; refusing CUDA allocation: \(\d+, \d+\)")
HOSTS = (queue.PRIMARY, queue.BACKUP)
PORTO = "porto"
JOINT = "joint_1_2"
GROUPS = {"style": [(PORTO, "neutral"), (PORTO, "style")], "joint": [(PORTO, JOINT)]}


def rejected(host, folder, kind, arm):
    r = read_expected(host, folder + "/run.json", kind=kind, status="failed", city=PORTO, variant="E3-a",
                      arm=arm, split="validation", seed=42, test_dispatch_allowed=False, gpu_hours=0)
    error = r.get("error", "").strip().splitlines()
    if not error or not REFUSAL.fullmatch(error[-1]):
        raise RuntimeError(f"Refusing to retry a different validation failure: {host}:{folder}")
    files = call(host, "find", folder, "-type", "f", "-printf", "%P\n").splitlines()
    if files != ["run.json"]:
        raise RuntimeError(f"Validation already wrote predictions or other outputs: {host}:{folder}")
    return r


def retry_target(path, arm, attempt):
    suffix = "_val" if arm == JOINT else "_blind_val"
    if not path.endswith(suffix):
        raise ValueError(f"Unexpected validation path: {path}")
    return f"{path.removesuffix(suffix)}_retry{attempt}{suffix}"


def identity():
    states = {}
    for (city, arm) in GROUPS["style"] + GROUPS["joint"]:
        if arm == JOINT:
            path = f"artifacts/inference/{H4_BASE}_val"
            kind = "stage4_pilot10_val_inference"
            sha = H4_DIGEST
            log = f"artifacts/logs/{H4_BASE}_infer.launcher.xVRtwiG9.log"
            module = "htp_reproduction.stage4_pilot10_val_inference"
        else:
            path = style.arm_paths(city, arm, queue.BACKUP)[-1]
            sha, suffix = STYLE_LOG[arm]
            kind = "stage3_e_style_pilot10_inference"
            log = f"artifacts/logs/{style.name(city)}_{arm}_dual_host_infer.launcher.{suffix}.log"
            module = "htp_reproduction.stage3_e_style_pilot10_infer"
        r = rejected(queue.PRIMARY, path, kind, arm)
        if digest(queue.PRIMARY, path + "/run.json") != sha or call(queue.PRIMARY, "cat", log + ".exit") != "1":
            raise RuntimeError(f"Original immutable refusal changed: {path}")
        command = r["command"]
        if command[:5] != ["uv", "run", "--frozen", "python", "-m"] or command[5] != module:
            raise RuntimeError(f"Original invocation changed: {path}")
        pins = [("--terminal", "--terminal-sha256")]
        pins += [("--sft-run", "--sft-sha256")] if arm != JOINT else []
        for host in HOSTS:
            target = retry_target(path, arm, 2)
            if exists(host, target):
                raise RuntimeError(f"Existing retry must be adopted: {host}:{target}")
            for path_flag, sha_flag in pins:
                source = command[command.index(path_flag) + 1]
                if path_flag == "--sft-run":
                    source += "/run.json"
                if digest(host, source) != command[command.index(sha_flag) + 1]:
                    raise RuntimeError(f"Frozen adapter evidence changed: {host}:{source}")
        states[arm] = (path, kind, command, 2)
    return states


def execute_retry(states, city, arm, phase, host, gpu):
    if city != PORTO or phase != "infer":
        raise ValueError("Expected only matched Porto validation")
    path, kind, prior, attempt = states[arm]
    target = retry_target(path, arm, attempt)
    command = list(prior)
    command[command.index("--gpu") + 1] = str(gpu)
    command[command.index("--output") + 1] = target
    only = ["env", f"CUDA_VISIBLE_DEVICES={gpu}", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=2", "TOKENIZERS_PARALLELISM=false", *command]
    try:
        run_owned(host, Path(target).name, only, gpu=gpu)
    except GpuUnavailable:
        raise
    except RuntimeError:
        if not exists(host, target + "/run.json"):
            raise
        rejected(host, target, kind, arm)
        states[arm] = (path, kind, prior, attempt + 1)
        raise GpuUnavailable(f"{host}: preserved refused VAL {target}; next retry queued") from None
    expected = ({"total_requested_predictions": 16954} if arm == JOINT
                else {"completed_samples": style.COUNTS[city]})
    read_expected(host, target + "/run.json", kind=kind, status="completed", city=city, variant="E3-a",
                  arm=arm, split="validation", seed=42, test_dispatch_allowed=False, **expected)
    return target


def score(group, completion):
    if group == "style":
        return style.score(PORTO, completion)
    host, inference = completion[(PORTO, JOINT)]
    if host == queue.BACKUP:
        transfer = Path(stage4.__file__).with_name("transfer_stage2_portable_val.py")
        receipt = json.loads(subprocess.check_output([sys.executable, str(transfer), "--protocol", "h4",
                                                     "--inference-run", inference], text=True))
        if (receipt["status"], receipt["inference"], receipt["variant"]) != ("verified", inference, "E3-a"):
            raise RuntimeError("Unexpected H4 retry transfer receipt")
    run_owned(queue.PRIMARY, H4_BASE + "_retry_score", ["bash", stage4.SCORER, inference, H4_BASE])
    print(f"{PORTO}/{JOINT} independent score paths: {stage4.pair_paths(H4_BASE)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", action="store_true")
    args = parser.parse_args()
    states = identity()
    print("Porto neutral/style and Joint 1:2 zero-CUDA refusals and both-host inputs verified", flush=True)
    if args.dispatch:
        with Path(__file__).with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue.monitor(GROUPS, lambda *parts: execute_retry(states, *parts), score, "Porto VAL retries",
                          trained_hosts={key: HOSTS for keys in GROUPS.values() for key in keys})


if __name__ == "__main__":
    main()
