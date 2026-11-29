#!/usr/bin/env python3
"""Recover the three Stage 4 fits whose formal launch stopped before CUDA."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import time

import watch_paired_gpu_workflow as scheduler
import watch_stage4_e3a_pilot10 as h4
from watch_e2_chengdu_raw import call, exists
from watch_stage3_equant_pilot10 import CPU, GpuUnavailable, digest, read_expected, run_owned


P = h4.PRIMARY
KEYS = {
    ("porto", "joint_1_1", "default"): ("33e6bbf7bc30893044171f12a29cdc17feacb5d955487a422ddd7f3b8fb7f9df",
                                     "9aa6cb6004cc22873e27a4771b94c9de43fde2811454d65db4600eef7d912819"),
    ("porto", "joint_2_1", "default"): ("c3712d0be5f079fdd1acb58e0d78dcef935103cdd561c3e5786bbaf5a765aa29",
                                     "782ce19b815bf78e4672578c669fae7f51168bf4344d07189e593e92ea787b95"),
    ("chengdu", "joint_1_1", "continuous"): ("89be10ce13d5202da5a59c32bc727cf3897879fce29fa501bf23af1178046c9b",
                                            "91c062f6544b16592646022fecb9601235a26527506108d5894413a6321d60d3"),
}
GROUPS = {city: [key for key in KEYS if key[0] == city] for city in ("porto", "chengdu")}
REFUSAL = re.compile(r"RuntimeError: (?:GPU no longer idle; refusing CUDA allocation: \(\d+, \d+\)"
                     r"|Real argv reserves GPU: \d+|GPU \d+ is already claimed by this workspace)")
VAL = "artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json"
PORTO_12 = "stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1"
PORTO_CONTINUOUS = "stage4_porto_e3a_pilot10_joint_1_1_continuous_20261122_3090s_workflow_attempt1"


def zero_update(host, folder, arm):
    if not exists(host, folder + "/run.json"):
        return False
    row = json.loads(call(host, "cat", folder + "/run.json"))
    error = (row.get("error") or "").strip().splitlines()
    return (row.get("status") == "failed" and row.get("arm") == arm and row.get("gpu_hours") == 0
            and not row.get("optimizer_steps") and row.get("test_dispatch_allowed") is False
            and bool(error) and REFUSAL.fullmatch(error[-1]) is not None
            and call(host, "find", folder, "-type", "f", "-printf", "%P\n") == "run.json")


def set_args(command, **values):
    command = list(command)
    for flag, value in values.items():
        command[command.index("--" + flag.replace("_", "-")) + 1] = str(value)
    return command


def value(command, flag):
    return command[command.index("--" + flag) + 1]


def gpu_command(gpu, command):
    return ["env", f"CUDA_VISIBLE_DEVICES={gpu}", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=2", "TOKENIZERS_PARALLELISM=false", *command]


def attested():
    state = {}
    for key, (failed_sha, eng_sha) in KEYS.items():
        city, arm, control = key
        name = h4.stem(*key, h4.attempt_for(P))
        failed = f"artifacts/runs/{city}/{name}_sft"
        engineering = f"artifacts/checks/{name}_engineering"
        if not zero_update(P, failed, arm) or digest(P, failed + "/run.json") != failed_sha:
            raise RuntimeError(f"The selected SFT is not a verified empty refusal: {failed}")
        eng = read_expected(P, engineering + "/run.json", status="completed", mode="engineering", city=city,
                            arm=arm, seed=42, test_dispatch_allowed=False)
        if not eng["checkpoint_replay"]["passed"] or digest(P, engineering + "/run.json") != eng_sha:
            raise RuntimeError(f"Checkpoint evidence changed: {engineering}")
        row = read_expected(P, failed + "/run.json", kind="stage4_pilot10_joint_sft_full", mode="full",
                            status="failed", gpu=eng["gpu"], seed=42, arm=arm)
        if value(row["command"], "engineering-run") != engineering:
            raise RuntimeError("Formal attempt did not bind the original engineering replay")
        for host in h4.HOSTS:
            attempt = h4.attempt_for(host).removesuffix("1") + "2"
            result = call(host, "bash", h4.LAUNCHER, "--check", city, "E3-a", arm, "0", attempt, control)
            if not result.startswith(f"H4 source checks passed: {city} E3-a {arm} {control}"):
                raise RuntimeError(f"H4 source not ready: {host}/{key}")
        state[key] = dict(next=2, infer=1, full=row["command"], eng=eng["command"],
                          engineering={(P, eng["gpu"]): engineering})
    return state


def train(state, key, host, gpu):
    city, arm, _ = key
    attempt = h4.attempt_for(host).removesuffix("1") + str(state["next"])
    state["next"] += 1
    name = h4.stem(*key, attempt)
    output = f"artifacts/runs/{city}/{name}_sft"
    terminal = f"artifacts/checks/{name}_sft_terminal.json"
    reusable = state["engineering"].get((host, gpu))
    engineering = reusable or f"artifacts/checks/{name}_engineering"
    full = gpu_command(gpu, set_args(state["full"], gpu=gpu, engineering_run=engineering, output=output))
    launch = full
    if not reusable:
        replay = gpu_command(gpu, set_args(state["eng"], gpu=gpu, output=engineering))
        launch = ["bash", "-c", shlex.join(replay) + " && " + shlex.join(full)]
    try:
        run_owned(host, name + "_sft", launch, gpu=gpu)
    except RuntimeError:
        if zero_update(host, output, arm):
            proof = read_expected(host, engineering + "/run.json", status="completed", mode="engineering",
                                  city=city, arm=arm, gpu=gpu)
            if not proof["checkpoint_replay"]["passed"]:
                raise RuntimeError(f"Independent replay rejected: {engineering}")
            state["engineering"][(host, gpu)] = engineering
            raise GpuUnavailable(f"{host}: preserved zero-CUDA full attempt {output}") from None
        if not reusable and zero_update(host, engineering, arm):
            raise GpuUnavailable(f"{host}: preserved zero-CUDA replay attempt {engineering}") from None
        raise
    sha = digest(host, output + "/run.json")
    verifier = [*CPU, "-m", "htp_reproduction.verify_stage4_pilot10_joint_sft"]
    for flag in ("packet", "packet-sha256", "preflight", "preflight-sha256"):
        verifier += ["--" + flag, value(state["full"], flag)]
    run_owned(host, name + "_sft_terminal",
              [*verifier, "--sft-run", output, "--sft-run-sha256", sha, "--output", terminal])
    read_expected(host, terminal, status="passed", city=city, arm=arm, sft_run_sha256=sha,
                  test_dispatch_allowed=False)
    state.update(name=name, terminal=terminal)
    return host


def infer(state, key, host, gpu):
    city, arm, _ = key
    plan = read_expected(host, VAL, status="completed", seed=42, test_dispatch_allowed=False)
    packet = plan["arms"][city + "/E3-a"]
    tag = state["name"] if state["infer"] == 1 else f"{state['name']}_retry{state['infer']}"
    target = f"artifacts/inference/{tag}_val"
    command = ["uv", "run", "--frozen", "python", "-m", "htp_reproduction.stage4_pilot10_val_inference",
               "--gpu", str(gpu), "--train-packet", value(state["full"], "packet"),
               "--val-packet", packet["packet"], "--val-packet-sha256", packet["packet_sha256"],
               "--val-preflight", VAL, "--val-preflight-sha256", digest(host, VAL),
               "--terminal", state["terminal"], "--terminal-sha256", digest(host, state["terminal"]),
               "--output", target]
    try:
        run_owned(host, tag + "_infer", gpu_command(gpu, command), gpu=gpu)
    except RuntimeError:
        if zero_update(host, target, arm):
            state["infer"] += 1
            raise GpuUnavailable(f"{host}: preserved zero-CUDA VAL attempt {target}") from None
        raise
    read_expected(host, target + "/run.json", status="completed", city=city, arm=arm,
                  split="validation", test_dispatch_allowed=False)
    return target


def other_inference(city, arm):
    while True:
        for host in h4.HOSTS:
            tag = h4.stem(city, arm, "default", h4.attempt_for(host))
            folder = f"artifacts/inference/{tag}_val"
            path = folder + "/run.json"
            if exists(host, path):
                row = json.loads(call(host, "cat", path))
                if row["status"] == "completed":
                    return h4.scored(host, folder, "joint")
        time.sleep(45)


def comparison(city, name, pairs):
    args = [v for flag, paths in pairs for v in ["--" + flag, *paths]]
    out = f"artifacts/diagnostics/stage4_{city}_e3a_pilot10_{name}_comparison_seed42_{h4.ATTEMPT}.json"
    run_owned(P, Path(out).stem, [*CPU, "-m", f"htp_reproduction.stage4_pilot10_{h4.COMPARISONS[name]}",
                                  *args, "--output", out])
    read_expected(P, out, status="completed", city=city, variant="E3-a", test_dispatch_allowed=False)


def score(city, completed):
    pairs = {key[1]: h4.scored(host, path, "recovered") for key, (host, path) in completed.items()}
    if city == "chengdu":
        comparison(city, "continuous", [("discrete", other_inference(city, "joint_1_1")),
                                        ("continuous", pairs["joint_1_1"])])
        return
    comparison(city, "continuous", [("discrete", pairs["joint_1_1"]),
                                    ("continuous", h4.pair_paths(PORTO_CONTINUOUS))])
    pairs["g_only"] = h4.prior_paths(city)
    pairs["u_only"] = other_inference(city, "u_only")
    while not all(exists(P, file) for file in (
        f"artifacts/diagnostics/{PORTO_12}_val_g_score/run.json",
        f"artifacts/diagnostics/{PORTO_12}_val_u_score.json",
    )):
        time.sleep(45)
    pairs["joint_1_2"] = h4.pair_paths(PORTO_12)
    comparison(city, "joint", [("pair", pairs[arm]) for arm in h4.ARMS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", action="store_true")
    flags = parser.parse_args()
    states = attested()
    print("Three Stage 4 fits and original engineering receipts authenticated", flush=True)
    if flags.dispatch:
        def execute(city, arm, control, phase, host, gpu):
            key = city, arm, control
            operation = train if phase == "sft" else infer
            return operation(states[key], key, host, gpu)

        with Path(__file__).with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            scheduler.monitor(GROUPS, execute, score, "Stage 4 fit retries")


if __name__ == "__main__":
    main()
