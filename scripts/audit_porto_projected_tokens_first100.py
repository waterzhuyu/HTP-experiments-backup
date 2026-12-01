"""Verify the first 100 Porto projected-token updates against the frozen H4 stream."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage4_pilot10_joint_sft_run import expected_trace
from htp_reproduction.stage4_pilot10_train_stream import JointTrainPacket

fit = Path(sys.argv[1])
run = json.loads((fit / "run.json").read_bytes())
assert (run["city"], run["variant"], run["arm"], run["seed"], run["mode"], run["gpu"],
        run["test_dispatch_allowed"]) == ("porto", "E3-a", "joint_1_1", 42, "full", 1, False)
assert run["status"] in ("running", "completed") and run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
contract = run["contract"]
assert len(run["budget"]["per_epoch_task_quotas"]) == 2 and contract["planned_updates"] == 1606
assert run["budget"]["planned_optimizer_steps"] == 1606 and run["budget"]["target_tokens"] == 3905766
initialization = contract["token_initialization"]
assert initialization["scheme"] == "projected"
init_path = Path(initialization["folder"])
assert sha256(init_path/"run.json") == initialization["receipt_sha256"] == (
    "24f18c0487ce69bc08ac75b6c6bde50115cd0487cb01aa0ef9d1e09db0f852ab")
assert sha256(init_path/"initial_rows.npz") == initialization["rows_sha256"] == (
    "e248267133b026558f0efa52642a435f4fdb1f911023e37e99861dd3b4ce2a48")
packet_path = ROOT/"artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1"
preflight = ROOT/"artifacts/checks/stage4_porto_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1"
packet = JointTrainPacket(packet_path, contract["packet_sha256"])
ledger = expected_trace(preflight, contract["preflight_sha256"], packet, run["arm"])
assert len(ledger) == 1606
with (fit / "steps.jsonl").open("rb") as stream:
    lines = list(itertools.islice(stream, 100))
assert len(lines) == 100 and all(line.endswith(b"\n") for line in lines)
weighted = 0.0
targets = 0
tasks = {}
for step, (line, expected) in enumerate(zip(lines, ledger[:100], strict=True), 1):
    actual = json.loads(line)
    assert actual["preflight"] == expected and step == expected["update"] and expected["epoch"] == 1
    assert actual["samples"] == expected["samples"] == 64 and actual["microbatches"] == 32
    assert actual["supervised_tokens"] == expected["target_tokens"]
    assert math.isfinite(actual["gradient_norm"]) and math.isfinite(actual["loss"])
    assert sum(expected["task_counts"].values()) == 64
    for task, visits in expected["task_counts"].items():
        tasks[task] = tasks.get(task, 0) + visits
    targets += actual["supervised_tokens"]
    weighted += actual["loss"] * actual["supervised_tokens"]
assert sum(tasks.values()) == 6400 and len(tasks) == 7
packet.evidence.recheck()
print(json.dumps(dict(kind="porto_projected_tokens_first100_training_audit", status="passed", seed=42,
    git_revision=run["git_revision"], verified_steps=100, planned_steps=1606, visits=sum(tasks.values()),
    task_visits=tasks, supervised_tokens=targets, token_weighted_loss=weighted / targets,
    journal_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), packet_sha256=contract["packet_sha256"],
    preflight_sha256=contract["preflight_sha256"], initialization=initialization, test_dispatch_allowed=False)))
