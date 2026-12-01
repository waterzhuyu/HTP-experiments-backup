"""Audit completed Chengdu Joint 1:1 VAL task outputs while the seven-task job runs."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from htp_reproduction.common import ROOT
from htp_reproduction.stage3_e5_pilot10_training import code_paths, verify_code
from htp_reproduction.stage4_pilot10_val_inference import frozen_eval_plan
from htp_reproduction.stage4_pilot10_val_inputs import ValidationPacket
from htp_reproduction.stage4_pilot10_val_predictions import ValidationPredictions

output = Path(sys.argv[1])
task = sys.argv[2]
assert task in ("given_route", "origin_destination")
manifest_bytes = (output / "run.json").read_bytes()
run = json.loads(manifest_bytes)
assert (run["kind"], run["arm"], run["city"], run["variant"], run["seed"], run["split"],
        run["test_dispatch_allowed"]) == (
    "stage4_pilot10_val_inference", "joint_1_1", "chengdu", "E3-a", 42, "validation", False)
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
assert run["val_packet_sha256"] == "7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56"
assert run["sft_terminal_sha256"] == "9b4ca6cb627f1c411a0bf60419f726690173adace98a0b0927a1059d6f147c7e"
packet = ValidationPacket(run["val_packet"], run["val_packet_sha256"])
assert len(packet.ids) == 2605
packet.evidence.check(Path(run["sft_terminal"]), run["sft_terminal_sha256"])
module = ROOT / "src/htp_reproduction/stage4_pilot10_val_inference.py"
verify_code(run, packet.evidence, paths=code_paths(module))
budgets, expected = frozen_eval_plan(
    SimpleNamespace(val_preflight=run["val_preflight"], val_preflight_sha256=run["val_preflight_sha256"]),
    packet,
)
assert budgets == run["fixed_reservation"]
spec = run["tasks"][task]
assert {key: spec[key] for key in expected[task]} == expected[task]
sampled_files = {str(Path(item["path"]).relative_to(output)): item["sha256"] for item in spec["shards"]}
assert len(sampled_files) == 3
journal = output / task / "batches.jsonl"
sampled_files[str(journal.relative_to(output))] = spec["journal_sha256"]
assert {str(path.relative_to(output)) for path in (output / task).iterdir()} == set(sampled_files)
# The row reader requires a complete whole-run object in its constructor. Bind the
# already sealed single-task inventory and use the identical row-level validator.
class SealedTaskPredictions(ValidationPredictions):
    def __init__(self):
        self.root = output
        self.packet = packet
        self.evidence = packet.evidence
        self.record = dict(run, output_sha256=sampled_files)
        self.tokenizer = None

predictions = SealedTaskPredictions()
rows = predictions.rows(task)
assert len(rows) == len(packet.ids)
assert sum(row["stopped_on_eos"] for row in rows) == spec["eos_stopped_samples"]
assert sum(row["hit_generation_cap"] for row in rows) == spec["capped_samples"]
assert sum(row["generated_tokens"] for row in rows) == spec["output_tokens"]
lines = [json.loads(line) for line in journal.read_bytes().splitlines()]
assert len(lines) == spec["batches"]
offset = 0
for index, (event, batch) in enumerate(zip(lines, packet.batches(task, run["batch_size"]), strict=True), 1):
    selected = rows[offset:offset + len(batch)]
    offset += len(batch)
    assert event["batch"] == index and event["samples"] == len(batch) and event["completed_samples"] == offset
    assert (event["first_traj_id"], event["last_traj_id"]) == (batch[0]["traj_id"], batch[-1]["traj_id"])
    assert event["prefix_tokens"] == sum(item["prefix_tokens"] for item in batch)
    assert event["output_tokens"] == sum(item["generated_tokens"] for item in selected)
    assert math.isfinite(event["inference_seconds"]) and event["inference_seconds"] > 0.0
predictions.evidence.recheck()
assert json.loads((output / "run.json").read_bytes())["tasks"][task] == spec
print(json.dumps(dict(kind="chengdu_joint_1_1_sealed_val_task_input_audit", status="passed",
    task=task, split=run["split"], seed=42, run_status_at_read=run["status"],
    git_revision=run["git_revision"], val_packet_sha256=run["val_packet_sha256"],
    terminal_sha256=run["sft_terminal_sha256"], rows=spec["rows"], batches=spec["batches"],
    input_tokens=spec["input_tokens"], output_tokens=spec["output_tokens"],
    output_cap=spec["reserved_output_tokens"], eos_stopped_samples=spec["eos_stopped_samples"],
    capped_samples=spec["capped_samples"], audited_files=sampled_files,
    prediction_fingerprints_match=True, prompt_order_and_tokens_verified=True,
    validation_model_calls=0, gpu_hours=0, test_dispatch_allowed=False)))
