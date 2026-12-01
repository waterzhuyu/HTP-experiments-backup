"""Check the Chengdu random-backbone H4 checkpoint at update 500."""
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
        run["test_dispatch_allowed"]) == ("chengdu", "E3-a", "joint_1_1", 42, "full", 2, False)
assert run["status"] in ("running", "completed") and run["optimizer_steps"] >= 500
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
with (fit / "steps.jsonl").open("rb") as handle:
    lines = list(itertools.islice(handle, 500))
assert len(lines) == 500 and all(line.endswith(b"\n") for line in lines)
tasks, target, loss = {}, 0, 0.0
for i, (line, expected) in enumerate(zip(lines, ledger[:500], strict=True), 1):
    actual = json.loads(line)
    assert actual["preflight"] == expected and i == expected["update"] and expected["epoch"] == 1
    assert actual["samples"] == expected["samples"] == 64 and actual["microbatches"] == 32
    assert actual["supervised_tokens"] == expected["target_tokens"]
    assert math.isfinite(actual["gradient_norm"]) and math.isfinite(actual["loss"])
    for name, count in expected["task_counts"].items():
        tasks[name] = tasks.get(name, 0) + count
    target += actual["supervised_tokens"]
    loss += actual["loss"] * actual["supervised_tokens"]
assert sum(tasks.values()) == 32000 and len(tasks) == 7
checkpoint = fit / "checkpoints" / "update_000500"
meta = json.loads((checkpoint / "checkpoint.json").read_bytes())
assert meta["progress"] == dict(global_step=500, epoch=1, next_offset=32000)
assert meta["contract"] == contract and meta["saved_base_weights"] is False
state = checkpoint / "state.pt"
state_sha = sha256(state)
assert state_sha == meta["state_sha256"] == "699b72af3d39fddc013e681384dbe1a421c156cc21d415ad98ad9d73837a61d5"
if Path(run["latest_checkpoint"]["path"]).name == checkpoint.name:
    assert run["latest_checkpoint"]["state_sha256"] == state_sha
packet.evidence.recheck()
print(json.dumps(dict(kind="chengdu_random_backbone_checkpoint500_audit", status="passed", seed=42,
    git_revision=run["git_revision"], optimizer_steps=500, planned_steps=1616, task_visits=tasks,
    total_visits=sum(tasks.values()), supervised_tokens=target, token_weighted_loss=loss / target,
    checkpoint=str(state), state_bytes=state.stat().st_size, state_sha256=state_sha,
    step_prefix_sha256=hashlib.sha256(b"".join(lines)).hexdigest(), test_dispatch_allowed=False)))
