"""Verify the complete first Porto projected-token H4 training epoch."""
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
        run["test_dispatch_allowed"]) == ("porto", "E3-a", "joint_1_1", 42, "full", 1, False)
assert run["status"] in ("running", "completed") and run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
assert run["optimizer_steps"] >= 803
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
step = 803
trace = ledger[:step]
assert len(trace) == step and all(event["epoch"] == 1 for event in trace) and ledger[step]["epoch"] == 2
with (fit / "steps.jsonl").open("rb") as stream:
    lines = list(itertools.islice(stream, step))
assert len(lines) == step and all(line.endswith(b"\n") for line in lines)
rows = [json.loads(line) for line in lines]
totals, epochs, _ = audit_steps(rows, trace)
assert totals["updates"] == step and totals["samples"] == 51378 and trace[-1]["samples"] == 50
tasks = {}
for event in trace:
    for task, count in event["task_counts"].items():
        tasks[task] = tasks.get(task, 0) + count
assert tasks == run["budget"]["per_epoch_task_quotas"][0]
assert len(tasks) == 7 and sum(tasks.values()) == totals["samples"]
weighted = math.fsum(row["loss"] * row["supervised_tokens"] for row in rows) / totals["target_tokens"]
checkpoint = fit / "checkpoints" / "epoch_001"
state = checkpoint / "state.pt"
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
assert meta["contract"] == contract and meta["saved_base_weights"] is False
assert meta["progress"] == epochs["epoch_001"] == dict(global_step=step, epoch=1, next_offset=51378)
checksum = sha256(state)
record = run["epochs"][0]
assert (record["epoch"], record["step"], Path(record["path"]).name) == (1, step, checkpoint.name)
assert checksum == meta["state_sha256"] == record["state_sha256"]
packet.evidence.recheck()
print(json.dumps(dict(kind="porto_projected_tokens_epoch1_audit", status="passed", seed=42,
    git_revision=run["git_revision"], verified_steps=step, planned_steps=1606, visits=totals["samples"],
    task_visits=tasks, supervised_tokens=totals["target_tokens"], context_tokens=totals["context_tokens"],
    token_weighted_loss=weighted, packet_sha256=contract["packet_sha256"], preflight_sha256=contract["preflight_sha256"],
    journal_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), checkpoint=str(state),
    state_sha256=checksum, state_bytes=state.stat().st_size, initialization=initialization, test_dispatch_allowed=False)))
