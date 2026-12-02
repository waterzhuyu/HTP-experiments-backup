"""Read the terminal E4, E5, and H4 token-initialization results for the 10% plan."""
import argparse
import hashlib
import json
from pathlib import Path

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
    "stage3_porto_e4_pilot10_e3a_comparison_seed42_20261122_workflow_attempt1.json":
        "6e1ecf917fb34a909cdf1f78a6ca8c7a14f72e8294effdfe9dd0c1bc24e82a78",
    "stage4_chengdu_e3a_pilot10_tokens_comparison_seed42_20261122_workflow_attempt1.json":
        "acf085931065ffcda02226da1a5c7026ffd242a8a55923392bd54a807d86a21b",
    "stage4_chengdu_e3a_pilot10_token_init_training_dynamics_seed42_20261122_workflow_attempt1.json":
        "c17f397d66200a5dd25e35881f31e40cbd5966ca5cd51974905e1a01d9e436cf",
}
files = {}


def read(path, expected=None):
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
    return json.loads(raw)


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
    predictions = set()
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
                seed=42, test_dispatch_allowed=False, type_evaluation_allowed=False)
        assert set(inferred["tasks"]) == E4_TASKS and all(v["rows"] == n for v in inferred["tasks"].values())
        predictions.add(score["predictions_sha256"])
    assert len(predictions) == 3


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
    read(base / "metrics.json", item["metrics_sha256"])


def e5(row):
    require(row, mode="full_comparison", seed=42, data_fraction=.1,
            number_of_rows=20, independently_scored_workpoints=16)
    assert set(row["results"]) == set(VAL_TRIPS)
    assert set(row["porto_equivalence"]) == {"destination", "given_route"}
    for city, tasks in row["results"].items():
        assert set(tasks) == {"destination", "given_route"}
        for task, layouts in tasks.items():
            assert set(layouts) == LAYOUTS
            for layout, item in layouts.items():
                if city == "porto" and layout in {"rule_gap15s", "rule_gap30s"}:
                    ref = layouts["rule_gap0s"]
                    assert item["score_origin"] == "certified_shared_workpoint"
                    proof = row["porto_equivalence"][task]
                    report = read(proof["path"], proof["sha256"])
                    require(report, status="completed", city=city, task=task, reference_layout="rule_gap0s",
                            seed=42, test_dispatch_allowed=False, validation_model_calls=0, sft_updates=0)
                    for key in ("score_sha256", "metrics_sha256", "inference_sha256", "validation_ids_sha256"):
                        assert item[key] == ref[key]
                    continue
                e5_workpoint(city, task, layout, item)


def token_val(city, row):
    n = VAL_TRIPS[city]
    updates, tokens = (1616, 4210911) if city == "chengdu" else (1606, 3905766)
    require(row, city=city, seed=42, variant="E3-a", arm="joint_1_1")
    assert set(row["cost"]) == set(SCHEMES)
    assert set(row["metrics"]["generation"]) == G_TASKS and set(row["metrics"]["understanding"]) == U_TASKS
    predictions = set()
    for arm in SCHEMES:
        gpath, gsha, upath, usha = arguments(row, "--" + arm, 4)
        g, u = read(gpath, gsha), read(upath, usha)
        assert set(g["metrics"]) == G_TASKS and set(u["metrics"]) == U_TASKS
        assert g["inference_sha256"] == u["inference_sha256"] and g["inference"] == u["inference"]
        inferred = read(Path(g["inference"]) / "run.json", g["inference_sha256"])
        require(inferred, status="completed", seed=42, split="validation",
                city=city, total_requested_predictions=7*n, test_dispatch_allowed=False)
        assert set(inferred["tasks"]) == G_TASKS | U_TASKS
        assert all(d["rows"] == n for d in inferred["tasks"].values())
        require(row["cost"][arm], actual_updates=updates, trained_target_tokens=tokens, validation_requests=7*n)
        predictions.add(g["inference_sha256"])
    assert len(predictions) == 2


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
        "E5 切分": [(e5_path, "stage3_e5_pilot10_downstream_compare", "validation", None, None)],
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
            elif check is None:
                e5(row)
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
