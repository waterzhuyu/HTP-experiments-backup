"""Pair completed E2 route scores on identical public validation requests."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from .common import ROOT, dump_json, revision, sha256
from .stage3_e2_pilot10_route_sft import utcnow


ROUTE_KIND = "stage3_e2_pilot10_qwen_route_eval"
CROSS_CITY_KIND = "stage3_e2_pilot10_cross_city_eval"
COUNT_METRICS = {
    "decoded_over_all": "reached",
    "legal_over_all": "topology",
    "endpoints_over_all": "endpoints",
    "legal_and_endpoints_over_all": "valid_route",
    "exact_over_all": "exact",
    "road_occurrence_f1": "road_f1",
    "directed_transition_f1": "transition_f1",
}
DECODED_METRICS = {
    "route_length_mae_m_decoded": "metres_mae",
    "road_count_mae_decoded": "hop_mae",
}
PAIR_LABELS = ("neither", "factors_only", "raw_only", "both")


def read_pinned(path, expected_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return raw


def checked_record(directory, digest, representation, source, target):
    path = directory / "run.json"
    score = json.loads(read_pinned(path, digest))
    if (score["status"], score["operation"], score["split"], score["seed"],
            score["test_dispatch_allowed"]) != ("completed", "score", "validation", 42, False):
        raise ValueError(f"Expected a completed seed42 VAL score: {path}")
    if score["kind"] == CROSS_CITY_KIND:
        contract = score["contract"]
        identity = (contract["source_domain"], contract["target_domain"], contract["representation"])
        requested, horizon, prompt = (contract[k] for k in ("requested", "horizon", "public_prompt_sha256"))
        cap = contract["max_new_tokens"]
    elif score["kind"] == ROUTE_KIND and score["decode"] == "graph":
        identity = score["source_domain"], score["domain"], score["representation"]
        requested, horizon, prompt = (score[k] for k in ("requested", "horizon", "validation_prompt_sha256"))
        cap = score["max_new_tokens"]
    else:
        raise ValueError(f"Expected graph-constrained E2 evidence: {path}")
    width = 1 if representation == "raw" else 4
    if identity != (source, target, representation) or horizon != 256 or cap != width * horizon + 3:
        raise ValueError(f"E2 score scope or token budget differs: {path}")
    if requested <= 0 or score["metrics"]["validation_trips"] != requested:
        raise ValueError(f"Unexpected validation denominator: {path}")
    scope = dict(source=source, target=target, requested=requested, horizon=horizon,
                 prompt_sha256=prompt, corpus_sha256=score["corpus_sha256"],
                 conditions_sha256=score["conditions_sha256"])
    ledger = directory / "route_scores.jsonl"
    rows = [json.loads(line) for line in read_pinned(ledger, score["route_scores_sha256"]).splitlines()]
    if len(rows) != requested:
        raise ValueError(f"Route score ledger has the wrong number of rows: {ledger}")
    for row in rows:
        m = row["metrics"]
        for label in ("exact", "valid_route", "reached"):
            if type(m[label]) is not int or not 0 <= m[label] <= 1:
                raise ValueError(f"Nonbinary {label} in {ledger}")
        if m["exact"] > m["valid_route"] or m["valid_route"] > m["reached"]:
            raise ValueError(f"Inconsistent exact, legal, or decoded counts in {ledger}")
    values = score["metrics"]
    decoded = sum(row["metrics"]["reached"] for row in rows)
    for mapping, count in ((COUNT_METRICS, requested), (DECODED_METRICS, decoded)):
        for label, field in mapping.items():
            numbers = [row["metrics"][field] for row in rows if row["metrics"][field] is not None]
            actual = math.fsum(numbers) / count if count else None
            expected = values[label]
            if actual is None and expected is None:
                continue
            if actual is None or expected is None or not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-12):
                raise ValueError(f"Ledger differs from certified metric {label}: {ledger}")
    return scope, rows, values, {"score": str(path), "score_sha256": digest,
                                 "ledger": str(ledger), "ledger_sha256": score["route_scores_sha256"],
                                 "inference_sha256": score.get("source_inference_sha256", score.get("prediction_sha256")),
                                 "token_cap": cap, "score_git_revision": score["git_revision"]}


def compare(raw, factors):
    raw_scope, raw_rows, raw_metrics, raw_source = raw
    factor_scope, factor_rows, factor_metrics, factor_source = factors
    if raw_scope != factor_scope:
        raise ValueError("The two score receipts do not share the same frozen prompt and corpus")
    seen = set()
    identity_sha = hashlib.sha256()
    exact = Counter()
    for a, b in zip(raw_rows, factor_rows, strict=True):
        identity = tuple(a[k] for k in ("traj_id", "origin", "destination"))
        if identity != tuple(b[k] for k in ("traj_id", "origin", "destination")) or identity[0] in seen:
            raise ValueError("The two score ledgers do not share unique ordered VAL identities and endpoints")
        seen.add(identity[0])
        identity_sha.update((json.dumps(identity, separators=(",", ":")) + "\n").encode())
        exact[PAIR_LABELS[2 * a["metrics"]["exact"] + b["metrics"]["exact"]]] += 1
    deltas = {k: factor_metrics[k] - raw_metrics[k] if factor_metrics[k] is not None and raw_metrics[k] is not None else None
              for k in (*COUNT_METRICS, *DECODED_METRICS, "mean_generated_tokens", "max_generated_tokens")}
    return dict(scope=raw_scope, ordered_request_identity_sha256=identity_sha.hexdigest(),
                exact_pair_counts={label: exact[label] for label in PAIR_LABELS},
                metrics={"raw": raw_metrics, "factors": factor_metrics}, factors_minus_raw=deltas,
                source_scores={"raw": raw_source, "factors": factor_source})


def under_root(path):
    p = path.resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError(f"Expected an artifact inside the repository: {p}")
    return p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "target", "raw-sha256", "factors-sha256"):
        p.add_argument("--" + field, required=True)
    for field in ("raw", "factors", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    git = revision()
    record = compare(checked_record(under_root(a.raw), a.raw_sha256, "raw", a.source, a.target),
                     checked_record(under_root(a.factors), a.factors_sha256, "factors", a.source, a.target))
    out = under_root(a.output)
    out.mkdir(parents=True, exist_ok=False)
    record.update(kind="stage3_e2_pilot10_score_pair", status="completed", split="validation", seed=42,
                  test_dispatch_allowed=False, gpu_hours=0, git_revision=git, finished_utc=utcnow(),
                  source_code_sha256=sha256(Path(__file__)),
                  command=["uv", "run", "--frozen", "python", "-m", __spec__.name, *sys.argv[1:]])
    dump_json(out / "run.json", record)


if __name__ == "__main__":
    main()
