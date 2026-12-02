"""Verify a completed Porto E5 given-route validation prefix."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage2_sft_run import index_digest

stem = "stage3_porto_e5_rule_gap60s_pilot10_given_route"
name = stem + "_math_4090s_seed42_20261122_workflow_attempt6"
folder = ROOT / "artifacts" / "inference" / (name + "_val")
run = json.loads((folder / "run.json").read_bytes())
scope = dict(city="porto", layout="rule_gap60s", task="given_route", split="validation", mode="infer",
             seed=42, requested_unique_samples=2422, batch_size=16, max_new_tokens=1024, test_dispatch_allowed=False)
assert all(run[k] == v for k, v in scope.items())
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2" and run["gpu"] == 3
assert run["status"] in ("running", "completed") and run["completed_samples"] >= 16
assert run["sdpa_backend"] == "math" and run["launch_idle_recheck"] == [1, 0]
assert run["sft_sha256"] == "29ad3db4c9ed8ba7704e14106620f23aa5a9aac02d561d1de4aee26f46e22e64"
assert run["terminal_sha256"] == "240d08bedb4d053f09b0d7fa2e3a76bfa225d6d9b7e5e55e6eb4da1e07626f3d"
assert run["preflight_sha256"] == "9c539a409ea624a43fe871f0627b2e3d8daa8a1b0fde83017d1b43bb31835ac9"
package = Path("/home/guozuyu/htp-private-e5-val-20261202.HmVToxGj/package")
val_manifest = package / "artifacts" / "checks" / (stem + "_val_input_preflight_seed42_20261122_attempt1") / "run.json"
assert sha256(val_manifest) == "6ae5089598aafe4e0056f1f16731c373a7c8563db9b5732d2837d6bc3ddb61b7"
preflight = json.loads(val_manifest.read_bytes())
assert (preflight["requested_unique_samples"], preflight["mode"], preflight["split"]) == (2422, "preflight", "validation")
assert preflight["preflight_sha256"] == run["preflight_sha256"]
train_pre = package / Path(run["preflight"]).relative_to(ROOT) / "run.json"
assert sha256(train_pre) == run["preflight_sha256"]
data = json.loads(train_pre.read_bytes())
ids_path = Path(data["population_manifest"]) / "validation_traj_ids.npy"
ids_sha = sha256(ids_path)
assert preflight["source_sha256"][str(ids_path)] == ids_sha
ids = np.load(ids_path, allow_pickle=False)
assert ids.shape == (2422,) and np.all(np.diff(ids) > 0)
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1
assert 1 <= limit <= (len(ids) + 15) // 16
with (folder / "batches.jsonl").open("rb") as stream:
    lines = list(itertools.islice(stream, limit))
assert len(lines) == limit and all(line.endswith(b"\n") for line in lines)
totals = dict(samples=0, prefix_tokens=0, padded_input_slots=0, generated_tokens=0, inference_seconds=0.0)
for batch, line in enumerate(lines, 1):
    row = json.loads(line)
    first = totals["samples"]
    expected = ids[first:first+16]
    assert len(expected) and (row["batch"], row["samples"], row["completed_samples"]) == (
        batch, len(expected), first+len(expected))
    assert row["ids_sha256"] == index_digest(expected)
    assert 0 < row["prefix_tokens"] <= row["padded_input_slots"]
    assert 0 < row["generated_tokens"] <= row["samples"] * scope["max_new_tokens"]
    assert math.isfinite(row["inference_seconds"]) and row["inference_seconds"] > 0
    for name in totals:
        totals[name] += row[name]
assert totals["samples"] <= len(ids)
if run["status"] == "completed":
    assert run["completed_samples"] == len(ids)
print(json.dumps(dict(kind="porto_e5_gap60_given_route_val_verified_prefix", status="passed", **scope,
    git_revision=run["git_revision"], gpu=3, host="3090s", started_utc=run["started_utc"],
    preflight_sha256=run["preflight_sha256"], sft_sha256=run["sft_sha256"], terminal_sha256=run["terminal_sha256"],
    run_path=str(folder), verified_batches=limit, verified_totals=totals, last_manifest_samples=run["completed_samples"],
    val_ids_sha256=ids_sha, prefix_journal_sha256=hashlib.sha256(b"".join(lines)).hexdigest())))
