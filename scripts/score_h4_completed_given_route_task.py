"""Independently score a complete given-route shard set while other H4 tasks run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from htp_reproduction.common import ROOT, revision, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_generation_metrics import score_generated_population
from htp_reproduction.stage2_pilot10_generation_evaluate import reference_rows
from htp_reproduction.stage2_pilot10_task_corpus import pin
from htp_reproduction.stage3_e5_pilot10_training import code_paths, verify_code
from htp_reproduction.stage4_pilot10_g_score_run import GIVEN_ROUTE, decode_given_path, generation_sources
from htp_reproduction.stage4_pilot10_val_inference import frozen_eval_plan
from htp_reproduction.stage4_pilot10_val_predictions import ValidationPredictions
from htp_reproduction.stage4_pilot10_val_inputs import ValidationPacket
from htp_reproduction.stage4_pilot10_val_preflight import BATCH_SIZE

CONTROLS = {
    "chengdu": ("random_backbone", "backbone_initialization", "random", 2605,
                "1d1153f7bd1cae1aa7e06da513bc6e686a6501f90ae068c22d2bb462afde5c98"),
    "porto": ("projected_tokens", "token_initialization", "projected", 2422,
              "62ac469c46e4dab69043e7058934cecf677382ec49e30445b830a4b32c08b072"),
}


class GivenRoutePredictions(ValidationPredictions):
    def __init__(self, directory, run, terminal_sha, population):
        self.root = directory
        e = Evidence()
        module = ROOT / "src/htp_reproduction/stage4_pilot10_val_inference.py"
        verify_code(run, e, paths=code_paths(module))
        terminal = Path(run["sft_terminal"])
        assert sha256(terminal) == terminal_sha == run["sft_terminal_sha256"]
        e.check(terminal, terminal_sha)
        self.packet = ValidationPacket(run["val_packet"], run["val_packet_sha256"])
        assert self.packet.record["city"] == run["city"] and self.packet.record["variant"] == run["variant"]
        assert len(self.packet.ids) == population
        opts = SimpleNamespace(val_preflight=run["val_preflight"], val_preflight_sha256=run["val_preflight_sha256"])
        budgets, expected = frozen_eval_plan(opts, self.packet)
        assert budgets == run["fixed_reservation"] and run["batch_size"] == BATCH_SIZE
        task = run["tasks"][GIVEN_ROUTE]
        assert all(task[key] == value for key, value in expected[GIVEN_ROUTE].items())
        folder = self.root / GIVEN_ROUTE
        inventory = {f"{GIVEN_ROUTE}/batches.jsonl": task["journal_sha256"]}
        for index, item in enumerate(task["shards"]):
            path = folder / f"chunk_{index:06d}.parquet"
            assert str(path) == item["path"] and path.resolve(strict=True) == path
            inventory[str(path.relative_to(self.root))] = item["sha256"]
        assert {str(path.relative_to(self.root)) for path in folder.iterdir() if path.is_file()} == set(inventory)
        for name, checksum in inventory.items():
            e.check(self.root / name, checksum)
        self.evidence = self.packet.evidence
        self.evidence.hashes.update(e.hashes)
        self.record = dict(run, output_sha256=inventory)
        self.tokenizer = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", choices=CONTROLS)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--snapshot-sha256", required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    city = args.city
    control, field, scheme, population, terminal_sha = CONTROLS[city]
    directory = ROOT / "artifacts/inference" / (
        f"stage4_{city}_e3a_pilot10_joint_1_1_{control}_20261122_3090s_workflow_attempt1_val")
    snapshot = args.snapshot.resolve(strict=True)
    assert snapshot.is_relative_to(ROOT / "artifacts/checks")
    raw = snapshot.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.snapshot_sha256
    run = json.loads(raw)
    scope = dict(kind="stage4_pilot10_val_inference", city=city, variant="E3-a", arm="joint_1_1",
                 split="validation", seed=42, test_dispatch_allowed=False)
    assert all(run[key] == value for key, value in scope.items())
    assert run["status"] in ("running", "completed") and run["total_requested_predictions"] == population * 7
    proof = json.loads(Path(run["sft_terminal"]).read_bytes())
    assert proof["status"] == "passed" and proof[field]["scheme"] == scheme

    source = GivenRoutePredictions(directory, run, terminal_sha, population)
    predictions = source.rows(GIVEN_ROUTE)
    decoder, roads, references, _, public_route, provenance = generation_sources(source.packet)
    decoded = decode_given_path(predictions, public_route, decoder, city=city, variant=run["variant"],
                                num_roads=source.packet.record["num_roads"])
    # Load GPS reference data after prediction parsing and decoding.
    gold = reference_rows(references, "validation")
    pin(source.evidence, references["evidence"].hashes)
    metrics = score_generated_population(gold, decoded, roads, city)
    assert metrics["requested_samples"] == population
    source.evidence.recheck()
    assert sha256(snapshot) == args.snapshot_sha256
    full = directory / "run.json"
    if full.is_file():
        assert json.loads(full.read_bytes())["tasks"][GIVEN_ROUTE] == run["tasks"][GIVEN_ROUTE]
    scope.pop("kind")
    print(json.dumps(dict(kind="stage4_h4_frozen_given_route_scoring", status="completed", task=GIVEN_ROUTE,
        **scope, control=control, scheme=scheme, inference=str(directory),
        inference_snapshot=str(snapshot), inference_snapshot_sha256=args.snapshot_sha256,
        inference_snapshot_status=run["status"],
        terminal_sha256=terminal_sha, source_sha256=source.evidence.hashes, decoding_provenance=provenance,
        metrics=metrics, gpu_hours=0, inference_model_calls=0, seven_task_score=False,
        git_revision=revision()), sort_keys=True))


if __name__ == "__main__":
    main()
