"""Verify any available matching TRAIN prefix for Porto token initialization."""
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

random_fit, projected_fit = map(Path, sys.argv[1:3])
updates = int(sys.argv[3])
fit_paths = {"random": random_fit, "projected": projected_fit}
runs = {scheme: json.loads((path / "run.json").read_bytes()) for scheme, path in fit_paths.items()}
revision = "5071089c33ce8a966d4d650587ccc1c8f0bba6e2"
scope = dict(city="porto", variant="E3-a", arm="joint_1_1", seed=42, mode="full",
             git_revision=revision, test_dispatch_allowed=False)
contracts = {}
for scheme, run in runs.items():
    assert all(run[key] == value for key, value in scope.items())
    assert run["status"] in ("running", "completed")
    assert run["budget"]["planned_optimizer_steps"] == 1606
    assert run["budget"]["target_tokens"] == 3905766
    assert run["contract"]["token_initialization"]["scheme"] == scheme
    contracts[scheme] = run["contract"]
assert runs["random"]["budget"] == runs["projected"]["budget"]
random, projected = (contracts[scheme] for scheme in ("random", "projected"))
assert {key for key in random.keys() | projected.keys() if random.get(key) != projected.get(key)} == {"token_initialization"}
for k in ("folder", "receipt_sha256", "rows_sha256"):
    assert random["token_initialization"][k] == projected["token_initialization"][k]
terminal = ROOT / "artifacts/checks" / (projected_fit.name + "_terminal.json")
term_sha = sha256(terminal)
assert term_sha == "62ac469c46e4dab69043e7058934cecf677382ec49e30445b830a4b32c08b072"
proof = json.loads(terminal.read_bytes())
proj_journal = projected_fit / "steps.jsonl"
assert proof["status"] == "passed" and proof["sft_run_sha256"] == sha256(projected_fit / "run.json")
assert sha256(proj_journal) == runs["projected"]["steps_sha256"] == proof["source_sha256"][str(proj_journal.resolve())]

packet = JointTrainPacket(ROOT / "artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1",
                          random["packet_sha256"])
preflight = ROOT / "artifacts/checks/stage4_porto_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1"
schedule = expected_trace(preflight, random["preflight_sha256"], packet, "joint_1_1")
assert len(schedule) == 1606 and 1 <= updates <= len(schedule)
expected = schedule[:updates]
comparison, totals = {}, {}
for scheme, path in fit_paths.items():
    with (path / "steps.jsonl").open("rb") as stream:
        lines = list(itertools.islice(stream, updates))
    assert len(lines) == updates and all(line.endswith(b"\n") for line in lines)
    rows = [json.loads(line) for line in lines]
    counts, _, _ = audit_steps(rows, expected)
    ce = math.fsum(row["supervised_tokens"] * row["loss"] for row in rows) / counts["target_tokens"]
    comparison[scheme] = dict(path=str(path), weighted_cross_entropy=ce,
                              step_prefix_sha256=hashlib.sha256(b"".join(lines)).hexdigest())
    totals[scheme] = counts
assert totals["random"] == totals["projected"]
counts = totals["random"]
assert counts["updates"] == updates
assert counts["samples"] == sum(row["samples"] for row in expected)
assert counts["target_tokens"] == sum(row["target_tokens"] for row in expected)
packet.evidence.recheck()
print(json.dumps(dict(kind="porto_h4_token_init_matched_training", status="passed", split="train", **scope,
    updates=updates, visits=counts["samples"], target_tokens=counts["target_tokens"],
    context_tokens=counts["context_tokens"],
    projected_minus_random=comparison["projected"]["weighted_cross_entropy"] - comparison["random"]["weighted_cross_entropy"],
    arms=comparison, projected_terminal_sha256=term_sha, gpu_hours=0, validation_model_calls=0)))
