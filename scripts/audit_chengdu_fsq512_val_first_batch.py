"""Verify the first completed Chengdu FSQ512 matched given-route validation batch."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.stage2_sft_run import index_digest

stem = "stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1"
folder = ROOT / "artifacts" / "inference" / (stem + "_val")
run = json.loads((folder / "run.json").read_bytes())
scope = dict(city="chengdu", variant="E3-a", quantizer="fsq512", task="given_route", split="validation",
             operation="infer", seed=42, gpu=2, requested_unique_samples=2605, batch_size=16,
             max_new_tokens=256, test_dispatch_allowed=False)
assert all(run[name] == value for name, value in scope.items())
assert run["status"] in ("running", "completed") and run["completed_samples"] >= 16
assert run["git_revision"] == "5071089c33ce8a966d4d650587ccc1c8f0bba6e2" and run["launch_idle_recheck"] == [1, 0]
assert run["sft_sha256"] == "225ed32d07f5f0027c8877375424d93249d35d44370d95105f2be10d0e00e74c"
assert run["terminal_sha256"] == "fd352316f05576210d779112a0b43b8d54f268bacabe3064a65edb43c075de71"
assert run["corpus_sha256"] == "c3b04e95e94e3cf2a60e8bc0dac906df8bec477aedfd72087686d7e75d8e1d35"
assert run["control_corpus_sha256"] == "f23f401ba6fca750d705bb56f766f86e8eb1118fbaf5b0f525a99b57571daa1c"
candidate = ROOT/"artifacts"/"stage3_tasks"/(stem+"_given_route_corpus")/"run.json"
assert sha256(candidate) == run["corpus_sha256"]
corpus = json.loads(candidate.read_bytes())
ids_path = Path(corpus["population_manifest"])/"validation_traj_ids.npy"
ids_hash = sha256(ids_path)
assert corpus["source_sha256"][str(ids_path)] == ids_hash
ids = np.load(ids_path, allow_pickle=False)
assert ids.shape == (2605,) and np.all(np.diff(ids) > 0)
with (folder/"batches.jsonl").open("rb") as handle:
    line = handle.readline()
assert line.endswith(b"\n")
row = json.loads(line)
assert row["batch"] == 1 and row["samples"] == row["completed_samples"] == 16
assert row["ids_sha256"] == index_digest(ids[:16])
assert 0 < row["prefix_tokens"] <= row["padded_input_slots"]
assert 0 < row["generated_tokens"] <= 16*256 and row["inference_seconds"] > 0
assert math.isfinite(row["inference_seconds"])
print(json.dumps(dict(kind="chengdu_fsq512_val_first_batch_audit", status="passed", **scope,
    git_revision=run["git_revision"], host="3090s", run_path=str(folder), started_utc=run["started_utc"],
    sft_sha256=run["sft_sha256"], terminal_sha256=run["terminal_sha256"], corpus_sha256=run["corpus_sha256"],
    control_corpus_sha256=run["control_corpus_sha256"], validation_ids_sha256=ids_hash, first_batch=row,
    first_batch_journal_sha256=hashlib.sha256(line).hexdigest())))
