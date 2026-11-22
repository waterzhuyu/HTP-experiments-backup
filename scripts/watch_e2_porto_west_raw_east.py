#!/usr/bin/env python3
"""Dispatch the certified Porto West raw adapter's East graph VAL on either host."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time

from transfer_stage2_portable_val import E2_PLAN, RECEIVE, REMOTE_CHECKS, ROOT, remote
from watch_e2_chengdu_raw import call, exists
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import CPU, GpuUnavailable, run_owned


CORPUS = "artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1"
CORPUS_SHA = "c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26"
CONDITIONS = "artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1"
CONDITIONS_SHA = "8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5"
SFT = "artifacts/runs/porto/stage3_e2_porto_west_raw_qwen_math_4090s_seed42_sft_attempt1"
SFT_SHA = "72e92825f40518705cb79d8f830d63186a8eb0fa68c41baaf23fdbc2a1654f5d"
TERMINAL = f"artifacts/checks/{Path(SFT).name}_validation_terminal_attempt1.json"
TERMINAL_SHA = "f128e9146aa6997f2f3cd3af671e5d63755c6b25e644da9371e7a2c19e2a71e6"
PREFLIGHT = "artifacts/diagnostics/stage3_e2_porto_east_raw_qwen_eval_preflight_seed42_20261122_attempt1/run.json"
PREFLIGHT_SHA = "0af4f4050740e9198c70e56c5420868b6414aa61999c5e1154bba4ffa8b8fde1"
PROMPT_SHA = "53ea83d860761d678865fd799ec021b43a93d483c8566669140b814d472566d1"
STEM = "stage3_e2_porto_west_to_porto_east_raw_qwen_graph_val_seed42_20261122_attempt1"
PREDICTIONS = f"artifacts/inference/{STEM}"
SCORE = f"artifacts/diagnostics/{STEM}_scored"
LOG = f"artifacts/logs/{STEM}.log"
READY = f"artifacts/checks/{STEM}_backup_readiness.json"
MODULE = "htp_reproduction.stage3_e2_pilot10_route_eval"
COMMON = ("--domain", "porto_east", "--representation", "raw", "--decode", "graph",
          "--corpus", CORPUS, "--corpus-sha256", CORPUS_SHA,
          "--conditions", CONDITIONS, "--conditions-sha256", CONDITIONS_SHA)

INPUT_PLAN = REMOTE_CHECKS + r"""
preflight, preflight_sha, sft, sft_sha, terminal, terminal_sha = sys.argv[1:]
files = {preflight: preflight_sha, sft + '/run.json': sft_sha, terminal: terminal_sha}
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Original Porto certification or public preflight differs: '+name)
expected = json.loads(regular(preflight).read_bytes())['source_sha256']
for name, sha in expected.items():
    path = Path(name)
    if path.is_relative_to(root / 'artifacts'):
        if any(x in str(path) for x in ('raw_rows', 'train_ids', 'test_ids', '.parquet')):
            raise ValueError('Unexpected non-public evaluation input: '+name)
        files[str(path.relative_to(root))] = sha
    elif name not in {
        '/workspace/guozuyu/htp_data/traj_data/porto/rn/edge_info.csv',
        '/workspace/guozuyu/htp_data/traj_data/porto/rn/edge_graph.csv',
    }:
        raise ValueError('Unexpected source outside project artifacts: '+name)
# The static network and Qwen base must already exist on the receiving host.
for name, sha in json.loads(regular(sft + '/run.json').read_bytes())['adapter_sha256'].items():
    if Path(name).name != name:
        raise ValueError('Expected a flat final adapter inventory')
    files[sft + '/adapter/' + name] = sha
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Original portable Porto input differs: '+name)
print(json.dumps(dict(files=files)))
"""

MISSING = REMOTE_CHECKS + r"""
files = json.loads(sys.argv[1])['files']
missing = {}
for name, sha in files.items():
    if (root / name).exists():
        if digest(regular(name)) != sha:
            raise ValueError('Destination already contains different bytes: '+name)
    else:
        missing[name] = sha
print(json.dumps(dict(files=missing)))
"""

CHECK = r"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from htp_reproduction.common import dump_json, revision
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_sft_source import load_adapter_exact
from htp_reproduction.stage3_e2_pilot10_route_eval import checked_corpus, execute, target_tokenizer, verified_adapter
from htp_reproduction.stage3_e2_pilot10_route_sft import utcnow
from htp_reproduction.verify_stage3_e2_pilot10_route_sft import restore_model

preflight, preflight_sha, sft, sft_sha, terminal, terminal_sha, corpus, corpus_sha, conditions, conditions_sha, output = sys.argv[1:]
if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or Path(output).exists():
    raise ValueError('CPU-only check requires an unused readiness path')
torch.set_num_threads(1)
e = Evidence()
preflight = Path(preflight).resolve()
e.check(preflight, preflight_sha)
original = e.record(preflight)
a = SimpleNamespace(operation='preflight', representation='raw', domain='porto_east', decode='graph',
    corpus=Path(corpus).resolve(), corpus_sha256=corpus_sha, conditions=Path(conditions).resolve(),
    conditions_sha256=conditions_sha, sft_run=Path(sft).resolve(), sft_sha256=sft_sha,
    terminal=Path(terminal).resolve(), terminal_sha256=terminal_sha)
result = {}
execute(a, result, e)
if (result['requested'] != 773 or not result['all_ods_reachable']
        or any(original.get(key) != value for key, value in result.items())):
    raise ValueError('Backup Porto East inputs differ from the original real preflight')
trained, adapter, exported, vocab = verified_adapter(a, e)
canonical = target_tokenizer(a, checked_corpus(a, e), e)
if exported.backend_tokenizer.to_str() != canonical.backend_tokenizer.to_str():
    raise ValueError('Porto East raw vocabulary differs from the certified Porto West adapter')
model = load_adapter_exact(restore_model(trained, vocab), adapter)
ids = exported.encode('Road route:', add_special_tokens=False) + vocab['added_ids'][:3]
tokens = torch.tensor([ids], dtype=torch.long)
with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
    probe = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=True, return_dict=True)
if (tuple(probe.logits.shape) != (1, len(ids), len(exported)) or not torch.isfinite(probe.logits).all()
        or probe.past_key_values.get_seq_length() != len(ids)):
    raise ValueError('Restored Porto West adapter failed the synthetic CPU cache probe')
e.recheck()
dump_json(Path(output), dict(kind='stage3_e2_porto_west_raw_east_backup_readiness',
    status='passed', seed=42, split='validation', test_dispatch_allowed=False, validation_model_calls=0,
    source_domain='porto_west', domain='porto_east', representation='raw', sft_sha256=sft_sha,
    terminal_sha256=terminal_sha, preflight_sha256=preflight_sha, synthetic_probe_tokens=len(ids),
    adapter_tensors=len(adapter), results=result, source_sha256=e.hashes, git_revision=revision(),
    finished_utc=utcnow()))
"""

RETIRE = r"""
set -euo pipefail
pid=$1
start=$2
predictions=$3
score=$4
log=$5
proc=/proc/$pid
matches() {
    local stat
    stat=$(cat "$proc/stat") || return 1
    read -ra fields <<< "${stat##*) }"
    [[ "${fields[19]:-}" == "$start" && "${fields[0]:-}" != Z ]] || return 1
    [[ "$(tr '\0' ' ' < "$proc/cmdline")" == "bash scripts/run_e2_porto_region_qwen_validation.sh artifacts/runs/porto/stage3_e2_porto_west_raw_qwen_math_4090s_seed42_sft_attempt1 artifacts/checks/stage3_e2_porto_west_raw_qwen_math_4090s_seed42_engineering_attempt1 0 3 1 " ]]
}
matches
kill -STOP "$pid"
trap 'kill -CONT "$pid" 2>/dev/null || true' EXIT
for retry in {1..10}; do
    matches
    [[ "${fields[0]}" != T ]] || break
    sleep .1
done
[[ "${fields[0]}" == T && ! -e "$predictions" && ! -e "$score" && ! -e "$log" ]]
for child in $(pgrep -P "$pid" || true); do
    action=$(cat "/proc/$child/comm" 2>/dev/null || true)
    [[ -z "$action" || "$action" == sleep ]]
done
kill -TERM "$pid"
echo retired
"""

GPU = r"""
set -euo pipefail
gpu=$1
log=$2
output=$3
shift 3
test ! -e "$output"
test ! -e "$log"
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
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false     uv run --frozen python "$@" >"$log" 2>&1
"""


def inventory(host, code, *args):
    return json.loads(remote(host, ["python3", "-c", code, *args], capture_output=True, text=True).stdout)


def transfer(source, destination, plan):
    if not plan["files"]:
        return
    command = f"cd {shlex.quote(ROOT)} && " + shlex.join(
        ["tar", "--verbatim-files-from", "--no-recursion", "-cf", "-", "--", *plan["files"]])
    with subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", source, command], stdout=subprocess.PIPE) as export:
        try:
            remote(destination, ["python3", "-c", RECEIVE, json.dumps(plan)], stdin=export.stdout)
        finally:
            export.stdout.close()
        if export.wait():
            raise RuntimeError(f"{source} transfer archive failed")


def check_sources():
    for host in (PRIMARY, BACKUP):
        for path, sha in ((PREFLIGHT, PREFLIGHT_SHA), (TERMINAL, TERMINAL_SHA), (f"{SFT}/run.json", SFT_SHA)):
            if call(host, "sha256sum", path).split()[0] != sha:
                raise ValueError(f"{host} {path} differs from the original")
    ready = json.loads(call(BACKUP, "cat", READY))
    expected = dict(status="passed", source_domain="porto_west", domain="porto_east", representation="raw",
                    seed=42, test_dispatch_allowed=False, sft_sha256=SFT_SHA,
                    terminal_sha256=TERMINAL_SHA, preflight_sha256=PREFLIGHT_SHA, validation_model_calls=0)
    if (any(ready.get(name) != value for name, value in expected.items())
            or ready["results"]["requested"] != 773
            or ready["results"]["validation_prompt_sha256"] != PROMPT_SHA):
        raise ValueError("Unexpected backup Porto East readiness certificate")
    print(f"{BACKUP} readiness {call(BACKUP, 'sha256sum', READY)}", flush=True)


def prepare():
    plan = inventory(PRIMARY, INPUT_PLAN, PREFLIGHT, PREFLIGHT_SHA, SFT, SFT_SHA, TERMINAL, TERMINAL_SHA)
    missing = inventory(BACKUP, MISSING, json.dumps(plan))
    transfer(PRIMARY, BACKUP, missing)
    print(f"Verified {len(plan['files'])} artifact hashes, transferred {len(missing['files'])}", flush=True)
    if not exists(BACKUP, READY):
        run_owned(BACKUP, f"{STEM}_backup_readiness", [*CPU, "-c", CHECK, PREFLIGHT, PREFLIGHT_SHA,
                  SFT, SFT_SHA, TERMINAL, TERMINAL_SHA, CORPUS, CORPUS_SHA, CONDITIONS, CONDITIONS_SHA, READY])
    check_sources()


def wait_for_inference():
    last = None
    while True:
        try:
            available = {host: status(host)["idle"] for host in (PRIMARY, BACKUP)}
        except (OSError, subprocess.SubprocessError):
            time.sleep(45)
            continue
        if available != last:
            print(f"Porto East available GPUs {available}", flush=True)
            last = available
        for host, gpus in available.items():
            for gpu in gpus:
                try:
                    run_owned(host, STEM, ["bash", "-c", GPU, "bash", str(gpu), LOG, PREDICTIONS,
                              "-m", MODULE, *COMMON, "--operation", "infer",
                              "--sft-run", SFT, "--sft-sha256", SFT_SHA,
                              "--terminal", TERMINAL, "--terminal-sha256", TERMINAL_SHA,
                              "--gpu", str(gpu), "--output", PREDICTIONS], gpu=gpu)
                except GpuUnavailable as e:
                    print(e, flush=True)
                    continue
                return host
        time.sleep(45)


def score_host(host):
    plan = inventory(host, E2_PLAN, PREDICTIONS)
    expected = dict(inference=PREDICTIONS, source="porto_west", target="porto_east", representation="raw",
                    sft_verification_sha256=TERMINAL_SHA)
    if any(plan.get(name) != value for name, value in expected.items()):
        raise ValueError("Expected complete original Porto West raw adapter predictions for Porto East")
    if host == BACKUP:
        transfer(BACKUP, PRIMARY, plan)
    if call(PRIMARY, "sha256sum", f"{PREDICTIONS}/run.json").split()[0] != plan["inference_sha256"]:
        raise ValueError("Primary prediction receipt differs")
    run_owned(PRIMARY, f"{STEM}_scored", [*CPU, "-m", MODULE, *COMMON, "--operation", "score",
              "--predictions", PREDICTIONS, "--predictions-sha256", plan["inference_sha256"], "--output", SCORE])
    report = json.loads(call(PRIMARY, "cat", f"{SCORE}/run.json"))
    if (report["status"] != "completed" or report["source_domain"] != "porto_west"
            or report["prediction_sha256"] != plan["inference_sha256"] or report["requested"] != 773):
        raise ValueError("Unexpected primary score receipt")
    print(call(PRIMARY, "sha256sum", f"{SCORE}/run.json"), json.dumps(report["metrics"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--replace-primary", nargs=2, metavar=("PID", "STARTTICKS"))
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    check_sources()
    if any(exists(host, path) for host in (PRIMARY, BACKUP) for path in (PREDICTIONS, SCORE, LOG)):
        raise RuntimeError("Porto East attempt already started; retain its current owner")
    if call(PRIMARY, "bash", "-c", RETIRE, "bash", *args.replace_primary, PREDICTIONS, SCORE, LOG) != "retired":
        raise RuntimeError("The legacy waiter was not retired")
    score_host(wait_for_inference())


if __name__ == "__main__":
    main()
