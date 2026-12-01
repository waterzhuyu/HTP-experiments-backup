"""Verify the first epoch of the Chengdu random-backbone H4 control."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage4_pilot10_joint_sft_run import expected_trace
from htp_reproduction.stage4_pilot10_train_stream import JointTrainPacket
from htp_reproduction.verify_stage4_pilot10_joint_sft import audit_steps

fit = Path(sys.argv[1])
run = json.loads((fit / "run.json").read_bytes())
assert (run["city"], run["variant"], run["arm"], run["seed"], run["mode"], run["gpu"],
        run["test_dispatch_allowed"]) == ("chengdu", "E3-a", "joint_1_1", 42, "full", 2, False)
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= 808
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
contract = run["contract"]
assert contract["planned_updates"] == run["budget"]["planned_optimizer_steps"] == 1616
assert run["budget"]["target_tokens"] == 4210911 and run["budget"]["train_examples"] == 103308
randomization = contract["backbone_initialization"]
assert (randomization["scheme"], randomization["base_seed"], randomization["adapter_seed"],
        randomization["added_row_seed"]) == ("random", 42, 42, 43)
packet_path = ROOT/"artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1"
preflight = ROOT/"artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1"
packet = JointTrainPacket(packet_path, contract["packet_sha256"])
ledger = expected_trace(preflight, contract["preflight_sha256"], packet, run["arm"])
assert len(ledger) == 1616
boundary = 808
trace = ledger[:boundary]
assert all(row["epoch"] == 1 for row in trace) and ledger[boundary]["epoch"] == 2
with (fit / "steps.jsonl").open("rb") as handle:
    lines = list(itertools.islice(handle, boundary))
assert len(lines) == boundary and all(line.endswith(b"\n") for line in lines)
observed = [json.loads(line) for line in lines]
totals, checkpoints, _ = audit_steps(observed, trace)
assert totals["samples"] == run["budget"]["examples_per_epoch"] == 51654
assert totals["updates"] == boundary and trace[-1]["samples"] == 6
tasks = {}
for event in trace:
    for task, count in event["task_counts"].items():
        tasks[task] = tasks.get(task, 0) + count
assert tasks == run["budget"]["per_epoch_task_quotas"][0]
assert sum(tasks.values()) == totals["samples"] and len(tasks) == 7
loss = math.fsum(row["loss"] * row["supervised_tokens"] for row in observed) / totals["target_tokens"]
assert checkpoints["epoch_001"] == dict(global_step=boundary, epoch=1, next_offset=51654)
checkpoint = fit / "checkpoints" / "epoch_001"
state = checkpoint / "state.pt"
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
assert meta["progress"] == checkpoints["epoch_001"]
assert meta["contract"] == contract and meta["saved_base_weights"] is False
record = run["epochs"][0]
assert record["step"] == boundary and record["epoch"] == 1 and Path(record["path"]).name == checkpoint.name
checksum = sha256(state)
assert checksum == meta["state_sha256"] == record["state_sha256"]
if Path(run["latest_checkpoint"]["path"]).name == checkpoint.name:
    assert run["latest_checkpoint"]["state_sha256"] == checksum
packet.evidence.recheck()
print(json.dumps(dict(kind="chengdu_random_backbone_epoch1_audit", status="passed", seed=42,
    git_revision=run["git_revision"], optimizer_steps=boundary, planned_steps=1616, task_visits=tasks,
    total_visits=totals["samples"], supervised_tokens=totals["target_tokens"], context_tokens=totals["context_tokens"],
    token_weighted_loss=loss, checkpoint=str(state), state_bytes=state.stat().st_size, state_sha256=checksum,
    step_prefix_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), test_dispatch_allowed=False)))
