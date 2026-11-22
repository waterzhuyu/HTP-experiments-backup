#!/usr/bin/env python3
"""Verify city-specific START TRAIN support against the E3-a E4 student packet."""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from htp_reproduction.common import ROOT, dump_json, revision, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e4_pilot10_e3a_sft import E3aTrainData
from htp_reproduction.stage3_e4_start_pilot10_teacher import load_data


CITY_INPUTS = {
    "chengdu": (
        "4fa118b4d4670db803f48a61241f42c220ecb90fa612709d63bcdd41ef721ce9",
        "14b04e69405a9bd629284daf9a98ffc6df5852ea23fcdabfaec291d02daec619",
        51653, 1315307,
    ),
    "porto": (
        "19e27a69aeaa2751e75f6bdf6b1451d3e0117a8e4410e5b8301125659965fc58",
        "2501b2532f970ade9ccbc1b298dede18bf63caca7719eb446e7da47a52d2dc9a",
        51377, 2266141,
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=CITY_INPUTS, default="chengdu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--features-sha256")
    args = parser.parse_args()
    if (args.features is None) != (args.features_sha256 is None):
        parser.error("Features and their SHA-256 must be paired")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU support verification requires empty CUDA visibility")
    torch.set_num_threads(1)
    git = revision()
    output = owned(args.output)
    if output.exists():
        raise FileExistsError(output)
    evidence = Evidence()
    city = args.city
    inputs_sha, packet_sha, expected_trips, expected_roads = CITY_INPUTS[city]
    teacher_inputs = owned(Path(f"artifacts/diagnostics/stage3_{city}_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2"))
    packet = owned(Path(f"artifacts/stage3_tasks/stage3_{city}_e4_pilot10_e3a_train_packet_seed42_20261122_attempt1"))
    _, rows, graph = load_data(SimpleNamespace(
        inputs=teacher_inputs, inputs_sha256=inputs_sha, city=city), evidence)
    features = owned(args.features) if args.features else None
    inputs = SimpleNamespace(packet=packet, packet_sha256=packet_sha, features=features,
        features_sha256=args.features_sha256, mode="full" if features else "preflight",
        arm="distill_weak" if features else "baseline")
    student = E3aTrainData(inputs, evidence)
    for field in ("traj_ids", "offsets", "road_ids"):
        if not np.array_equal(rows[field], student.aligned[field]):
            raise ValueError(f"Teacher and E3-a student differ on TRAIN {field}")
    if student.n != expected_trips or len(rows["road_ids"]) != expected_roads or len(student.ledger) != 6382:
        raise ValueError(f"Frozen {city} E4 TRAIN support differs")
    if features is not None:
        if len(student.features) != len(rows["road_ids"]) or len(student.weak) != student.n:
            raise ValueError("Every selected TRAIN trip and road occurrence need their feature or label")
        with np.load(features / "identity.npz", allow_pickle=False) as identity:
            for field in ("entry_seconds", "point_start", "point_stop"):
                if not np.array_equal(identity[field], rows[field]):
                    raise ValueError(f"Released teacher feature support differs on TRAIN {field}")
        export = evidence.record(features / "run.json")
        pool_path = features / "trip_cls.npy"
        evidence.check(pool_path, export["output_sha256"][pool_path.name])
        pool = np.load(pool_path, allow_pickle=False, mmap_mode="r")
        if pool.shape != (student.n, 256) or pool.dtype != np.float16 or not np.isfinite(pool).all():
            raise ValueError("Expected one finite FP16 CLS vector per frozen TRAIN trip")
        for start in range(0, len(student.features), 32768):
            if not np.isfinite(student.features[start:start + 32768]).all():
                raise ValueError("Every TRAIN road occurrence requires a finite teacher vector")
    evidence.recheck()
    script = Path(__file__).absolute()
    record = dict(kind=f"stage3_{city}_e4_e3a_start_alignment", status="passed",
        city=city, variant="E3-a", phase="release" if features else "preflight",
        seed=42, data_fraction=.1, split="train", test_dispatch_allowed=False,
        teacher_inputs=str(teacher_inputs), teacher_inputs_sha256=inputs_sha,
        packet=str(packet), packet_sha256=packet_sha, train_trips=student.n,
        road_occurrences=len(rows["road_ids"]), graph_edges=graph["edge_index"].shape[1],
        planned_student_updates=len(student.ledger), aligned_fields=["traj_ids", "offsets", "road_ids"],
        features_sha256=args.features_sha256, git_revision=git,
        check_source_sha256=sha256(script), source_sha256=evidence.hashes,
        command=["uv", "run", "--frozen", "python", str(script.relative_to(ROOT)),
                 "--output", str(output)],
        finished_utc=datetime.now(timezone.utc).isoformat())
    if city != "chengdu":
        record["command"] += ["--city", city]
    if features:
        record["command"] += ["--features", str(features), "--features-sha256", args.features_sha256]
    dump_json(output, record)
    print(f"Verified {student.n} TRAIN trips and {len(rows['road_ids'])} exact road occurrences.")


if __name__ == "__main__":
    main()
