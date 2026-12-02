"""Read the terminal E4, E5, and H4 token-initialization results for the 10% plan."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from htp_reproduction.stage3_e4_pilot10_e3a_compare import metrics_pair
from htp_reproduction.stage3_e5_pilot10_downstream_compare import values_for
from htp_reproduction.stage4_pilot10_token_init_compare import scores as token_init_scores

ROOT = Path.cwd()
DIAGNOSTICS = Path("artifacts/diagnostics")
VAL_TRIPS = {"chengdu": 2605, "porto": 2422}
VAL_IDS = {
    "chengdu": "9d70a6dd2fbd163cc6fb887da48f2e07fa9dc6b675d4f78ba177fc9aab629fc6",
    "porto": "249ed1f6e87313ff6e1e66a862b683838b9b3ad1c5218556544cb4ecbe504f0a",
}
LAYOUTS = {"road_only", "rule_gap0s", "rule_gap15s", "rule_gap30s", "rule_gap60s"}
E4_TASKS = {"given_route", "next_road", "congestion", "abnormal_stop"}
G_TASKS = {"given_route", "origin_destination"}
U_TASKS = {"destination", "next_road", "travel_type", "congestion", "abnormal_stop"}
SCHEMES = ("random", "projected")
PINS = {
    "stage3_e5_pilot10_downstream_full_comparison_seed42_20261201_attempt1.json":
        "09856287d1bbc3e4c36de89c4846ac775a24d123d9a6b5b011854699aeeb0521",
    "stage3_e5_five_layout_native_val_comparison_seed42_20261126_attempt1.json":
        "5a5eacde9aca115d0028c235062dc5e7f66261a2f44d92c0e4eeb4acfefafc2c",
    "stage3_porto_e4_pilot10_e3a_comparison_seed42_20261122_workflow_attempt1.json":
        "6e1ecf917fb34a909cdf1f78a6ca8c7a14f72e8294effdfe9dd0c1bc24e82a78",
    "stage4_chengdu_e3a_pilot10_tokens_comparison_seed42_20261122_workflow_attempt1.json":
        "acf085931065ffcda02226da1a5c7026ffd242a8a55923392bd54a807d86a21b",
    "stage4_chengdu_e3a_pilot10_token_init_training_dynamics_seed42_20261122_workflow_attempt1.json":
        "c17f397d66200a5dd25e35881f31e40cbd5966ca5cd51974905e1a01d9e436cf",
    "stage4_porto_e3a_pilot10_token_init_training_dynamics_seed42_20261122_workflow_attempt1.json":
        "cd53442ecf477424d1529dfcef81371fedee69229c57bcc10bc395a1a35800b1",
}
files = {}


def verified_bytes(path, expected=None):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(ROOT / "artifacts"):
        raise ValueError(f"Unexpected artifact path: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Digest differs: {path}")
    relative = str(path.relative_to(ROOT))
    if files.setdefault(relative, digest) != digest:
        raise ValueError(f"Artifact changed during audit: {path}")
    return raw


def read(path, expected=None):
    return json.loads(verified_bytes(path, expected))


def require(row, **scope):
    wrong = {k: (row.get(k), expected) for k, expected in scope.items() if row.get(k) != expected}
    if wrong:
        raise ValueError(f"{row.get('kind')}: {wrong}")


def result(path, kind, split):
    if not path.is_file():
        return None
    row = read(path, PINS.get(path.name))
    if row.get("status") in (None, "running"):
        return None
    require(row, kind=kind, status="completed", split=split, test_dispatch_allowed=False, gpu_hours=0)
    return row


def arguments(row, flag, count):
    command = row["command"]
    start = command.index(flag) + 1
    return command[start:start + count]


def e4_arm_training(city, arm, inference):
    fit, = arguments(inference, "--sft-run", 1)
    terminal, = arguments(inference, "--terminal", 1)
    fit_sha = inference["source_sft_sha256"]
    run = read(Path(fit) / "run.json", fit_sha)
    proof = read(terminal, inference["sft_terminal_sha256"])
    scope = dict(city=city, arm=arm, variant="E3-a", seed=42, test_dispatch_allowed=False,
                 type_evaluation_allowed=False, packet_sha256=inference["train_packet_sha256"])
    require(run, kind="stage3_e4_pilot10_e3a_student_sft", status="completed", mode="full",
            optimizer_steps=6382, planned_updates=6382, planned_epochs=2, data_fraction=.1,
            counts_for_formal_comparison=True, teacher_features_opened=arm != "baseline",
            weak_labels_opened=arm == "distill_weak", **scope)
    assert run["loss_weights"] == {"distill": 0. if arm == "baseline" else .1,
                                   "weak": .05 if arm == "distill_weak" else 0.}
    require(proof, kind="stage3_e4_pilot10_e3a_student_sft_terminal", status="passed",
            source_run_sha256=fit_sha, validated_schedule_sha256=run["validated_schedule_sha256"],
            gpu_hours=0, **scope)
    assert set(proof["permissible_evaluation_tasks"]) == E4_TASKS
    audit = proof["training_audit"]
    require(audit, steps=6382, final_adapter_equals_epoch2=True, optimizer_layout_verified=True)
    assert [epoch["steps"] for epoch in run["epochs"]] == [3191, 6382]
    assert sum(epoch["answer_tokens"] for epoch in run["epochs"]) == audit["answer_tokens"]
    assert (audit["weak_trips"] > 0) == (arm == "distill_weak")
    return (run["validated_schedule_sha256"], audit["samples"], audit["answer_tokens"], audit["roads"])


def e4(city, row):
    n = VAL_TRIPS[city]
    require(row, city=city, seed=42, variant="E3-a", type_evaluation_allowed=False)
    assert row["training_pairing"]["planned_updates"] == 6382
    expected = {"baseline", "distill", "distill_weak"}
    assert set(row["metrics"]) == expected
    assert set(row["comparisons"]) == {"distill_vs_baseline", "distill_weak_vs_baseline", "distill_weak_vs_distill"}
    assert row["protocol"] == {
        "understanding_equal_weight_absolute_gain": .01,
        "maximum_relative_htp_error_growth": .05,
        "maximum_relative_coverage_drop": .05,
    }
    predictions, training_schedules = set(), set()
    for arm in expected:
        flag = "--" + arm.replace("_", "-")
        folder, = arguments(row, flag, 1)
        sha, = arguments(row, flag + "-sha256", 1)
        path = Path(folder) / "run.json"
        assert row["source_sha256"][str(path.resolve())] == sha
        score = read(path, sha)
        require(score, status="completed", operation="score", city=city, seed=42, split="validation",
                arm=arm, test_dispatch_allowed=False, type_evaluation_allowed=False,
                excluded_evaluation_tasks=["travel_type"], training_pairing=row["training_pairing"])
        metrics = read(Path(folder) / "metrics.json", score["metrics_sha256"])
        assert metrics == score["metrics"] == row["metrics"][arm] and set(metrics) == E4_TASKS
        prediction, = arguments(score, "--predictions", 1)
        inferred = read(Path(prediction) / "run.json", score["predictions_sha256"])
        require(inferred, status="completed", operation="infer", split="validation", arm=arm,
                seed=42, test_dispatch_allowed=False, type_evaluation_allowed=False,
                source_sft_sha256=score["source_sft_sha256"], sft_terminal_sha256=score["sft_terminal_sha256"],
                train_packet_sha256=score["train_packet_sha256"])
        assert set(inferred["tasks"]) == E4_TASKS and all(v["rows"] == n for v in inferred["tasks"].values())
        predictions.add(score["predictions_sha256"])
        training_schedules.add(e4_arm_training(city, arm, inferred))
    assert len(predictions) == 3
    assert len(training_schedules) == 1
    for left, right in (("baseline", "distill"), ("baseline", "distill_weak"), ("distill", "distill_weak")):
        assert metrics_pair(row["metrics"][left], row["metrics"][right]) == row["comparisons"][f"{right}_vs_{left}"]


def e5_workpoint(city, task, layout, item):
    n = VAL_TRIPS[city]
    assert item["validation_ids_sha256"] == VAL_IDS[city]
    base = Path(item["score"])
    score = read(base / "run.json", item["score_sha256"])
    require(score, kind="stage3_e5_pilot10_val", status="completed", mode="score", city=city,
            task=task, layout=layout, split="validation", seed=42, data_fraction=.1,
            requested_unique_samples=n, max_new_tokens=1 if task == "destination" else 1024,
            gps_decode_executed=task == "given_route", test_dispatch_allowed=False,
            inference_sha256=item["inference_sha256"], metrics_sha256=item["metrics_sha256"])
    assert score["prediction_audit"]["all_ids_prefixes_stop_flags_and_journal_verified"]
    assert score["prediction_audit"]["rows"] == n
    metrics = read(base / "metrics.json", item["metrics_sha256"])
    assert values_for(task, metrics, n) == item["values"]


def e5_native(row):
    require(row, seed=42, data_fraction=.1, actual_budget_matched=False)
    by_key = {(item["city"], item["layout"]): item for item in row["runs"]}
    assert len(row["runs"]) == len(by_key) == len(VAL_TRIPS) * len(LAYOUTS)
    assert set(by_key) == {(city, layout) for city in VAL_TRIPS for layout in LAYOUTS}
    for city, n in VAL_TRIPS.items():
        population = Path("artifacts/pilot10") / f"stage234_{city}_pilot10_population_seed42_attempt1"
        ids = np.load(io.BytesIO(verified_bytes(population / "validation_traj_ids.npy", VAL_IDS[city])),
                      allow_pickle=False).tolist()
        assert len(ids) == len(set(ids)) == n
        base_metrics = by_key[city, "road_only"]["metrics"]
        for layout in LAYOUTS:
            item = by_key[city, layout]
            folder = Path(item["path"])
            run = read(folder / "run.json", item["run_sha256"])
            require(run, kind="e5_pilot10_native_validation_reconstruction", status="completed",
                    city=city, layout=layout, seed=42, data_fraction=.1, split="validation",
                    expected_samples=n, processed_samples=n, gpu_hours=0,
                    gps_support="ORACLE true native point counts and full route",
                    per_trip_sha256=item["per_trip_sha256"], git_revision=item["git_revision"])
            assert run["metrics"] == item["metrics"] and run["command"] == item["command"]
            native = verified_bytes(folder / "per_trip.jsonl", item["per_trip_sha256"])
            trips = [json.loads(line) for line in native.splitlines()]
            assert [trip["traj_id"] for trip in trips] == ids and item["samples"] == n
            metrics = item["metrics"]
            points = sum(trip["points"] for trip in trips)
            tuples = sum(trip["rq_tuples"] for trip in trips)
            tokens = sum(trip["target_tokens"] for trip in trips)
            assert points == item["native_points"] == metrics["gps"]["points"]
            assert tuples == item["rq_tuples"] and tokens == metrics["total_target_tokens"]
            rmse = math.sqrt(math.fsum(trip["gps_mse_m2"] * trip["points"] for trip in trips) / points)
            assert math.isclose(rmse, metrics["gps"]["rmse_m"], rel_tol=1e-12)
            assert math.isclose(26 * tuples / points, item["nominal_rq_bits_per_point"], rel_tol=1e-12)
            assert math.isclose(tokens / n, metrics["mean_target_tokens"], rel_tol=1e-12)
            relative = item["relative_to_road_only_percent"]
            assert math.isclose((rmse / base_metrics["gps"]["rmse_m"] - 1) * 100,
                                relative["gps_rmse"], rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose((tokens / base_metrics["total_target_tokens"] - 1) * 100,
                                relative["target_tokens"], rel_tol=1e-12, abs_tol=1e-12)


def e5(row):
    require(row, mode="full_comparison", seed=42, data_fraction=.1,
            number_of_rows=20, independently_scored_workpoints=16)
    assert set(row["results"]) == set(VAL_TRIPS)
    assert set(row["porto_equivalence"]) == {"destination", "given_route"}
    independent = set()
    for city, tasks in row["results"].items():
        assert set(tasks) == {"destination", "given_route"}
        for task, layouts in tasks.items():
            assert set(layouts) == LAYOUTS
            baseline = layouts["road_only"]["values"]
            for layout, item in layouts.items():
                values = item["values"]
                assert set(values) == set(baseline)
                assert item["delta_from_road_only"] == {
                    k: v - baseline[k] if v is not None and baseline[k] is not None else None
                    for k, v in values.items()
                }
                if city == "porto" and layout in {"rule_gap15s", "rule_gap30s"}:
                    ref = layouts["rule_gap0s"]
                    assert item["score_origin"] == "certified_shared_workpoint"
                    proof = row["porto_equivalence"][task]
                    report = read(proof["path"], proof["sha256"])
                    require(report, kind="stage3_e5_pilot10_equivalent_rule_workpoint", status="completed",
                            mode="publish", city=city, task=task, reference_layout="rule_gap0s",
                            seed=42, test_dispatch_allowed=False, validation_model_calls=0, sft_updates=0,
                            independently_trained_layouts=["rule_gap0s"])
                    assert set(report["layouts"]) == {"rule_gap0s", "rule_gap15s", "rule_gap30s"}
                    assert values == ref["values"]
                    for key in ("score_sha256", "metrics_sha256", "inference_sha256"):
                        assert item[key] == ref[key] == report["shared_workpoint"][key]
                    assert item["validation_ids_sha256"] == ref["validation_ids_sha256"]
                    continue
                e5_workpoint(city, task, layout, item)
                independent.add(item["inference_sha256"])
    assert len(independent) == 16


def token_val(city, row):
    n = VAL_TRIPS[city]
    updates, tokens = (1616, 4210911) if city == "chengdu" else (1606, 3905766)
    require(row, city=city, seed=42, variant="E3-a", arm="joint_1_1")
    assert set(row["cost"]) == set(SCHEMES)
    assert set(row["metrics"]["generation"]) == G_TASKS and set(row["metrics"]["understanding"]) == U_TASKS
    predictions, evaluations = set(), {}
    for arm in SCHEMES:
        gpath, gsha, upath, usha = arguments(row, "--" + arm, 4)
        g, u = read(gpath, gsha), read(upath, usha)
        assert row["source_sha256"][str(Path(gpath).resolve())] == gsha
        assert row["source_sha256"][str(Path(upath).resolve())] == usha
        assert set(g["metrics"]) == G_TASKS and set(u["metrics"]) == U_TASKS
        assert g["inference_sha256"] == u["inference_sha256"] and g["inference"] == u["inference"]
        inferred = read(Path(g["inference"]) / "run.json", g["inference_sha256"])
        require(inferred, status="completed", seed=42, split="validation",
                city=city, total_requested_predictions=7*n, test_dispatch_allowed=False)
        assert set(inferred["tasks"]) == G_TASKS | U_TASKS
        assert all(d["rows"] == n for d in inferred["tasks"].values())
        require(row["cost"][arm], actual_updates=updates, trained_target_tokens=tokens, validation_requests=7*n)
        predictions.add(g["inference_sha256"])
        evaluations[arm] = (g, u)
    assert len(predictions) == 2
    assert token_init_scores(evaluations["random"], evaluations["projected"]) == row["metrics"]


def token_dynamics(city, row):
    updates, tokens = (1616, 4210911) if city == "chengdu" else (1606, 3905766)
    require(row, city=city, variant="E3-a", arm="joint_1_1", inference_model_calls=0)
    require(row["overall"], first_update=1, last_update=updates, target_tokens=tokens)
    first, second = row["by_epoch"]
    require(first, first_update=1, last_update=updates//2)
    require(second, first_update=updates//2+1, last_update=updates)
    assert first["target_tokens"] + second["target_tokens"] == tokens
    for arm in SCHEMES:
        path, sha = arguments(row, "--" + arm, 2)
        record = read(path, sha)
        require(record, kind="stage4_pilot10_token_init_training_dynamics", status="completed",
                city=city, seed=42, scheme=arm, split="train", inference_model_calls=0, test_dispatch_allowed=False)
        assert record["training_loss"]["schedule_sha256"] == row["schedule_sha256"]
        levels = row["rq_row_displacement_by_level"][arm]
        assert {int(k): v["rows"] for k, v in levels.items()} == {1:32, 2:64, 3:128, 4:256}
        assert levels == record["rq_row_displacement_by_level"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    tag = "seed42_20261122_workflow_attempt1.json"
    e5_path = DIAGNOSTICS / "stage3_e5_pilot10_downstream_full_comparison_seed42_20261201_attempt1.json"
    checks = {
        "E4 意义": [(DIAGNOSTICS / f"stage3_{c}_e4_pilot10_e3a_comparison_{tag}",
                    "stage3_e4_pilot10_e3a_comparison", "validation", c, e4) for c in VAL_TRIPS],
        "E5 切分": [
            (DIAGNOSTICS / "stage3_e5_five_layout_native_val_comparison_seed42_20261126_attempt1.json",
             "stage3_e5_five_layout_native_val_comparison", "validation", None, e5_native),
            (e5_path, "stage3_e5_pilot10_downstream_compare", "validation", None, e5),
        ],
        "新token初始化": [
            (DIAGNOSTICS / f"stage4_{c}_e3a_pilot10_{stem}_{tag}", kind, split, c, check)
            for c in VAL_TRIPS for stem, kind, split, check in (
                ("tokens_comparison", "stage4_pilot10_token_init_comparison", "validation", token_val),
                ("token_init_training_dynamics", "stage4_pilot10_token_init_dynamics_comparison", "train", token_dynamics),
            )
        ],
    }
    waiting, completed = {}, []
    for name, items in checks.items():
        missing = []
        for path, kind, split, city, check in items:
            row = result(path, kind, split)
            if row is None:
                missing.append(str(path))
            elif city is None:
                check(row)
            else:
                check(city, row)
        if missing:
            waiting[name] = missing
        else:
            completed.append(name)
    print(json.dumps(dict(status="waiting" if waiting else "passed", completed=completed,
                          waiting=waiting, result_files=files), ensure_ascii=False, sort_keys=True))
    if args.require_complete and waiting:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
