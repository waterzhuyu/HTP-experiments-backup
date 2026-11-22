"""Compare certified Qwen outputs with frozen D5 routes on identical VAL requests."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e2_pilot10_route_eval import KIND, REGIONS, canonical_rows, checked_corpus, load_truth, outcome_metrics
from .stage3_e2_pilot10_route_sft import utcnow


BASELINES = ('graph_length_only', 'local_road_id_bigram', 'local_factor_bigram', 'source_factor_bigram')


def pinned_record(evidence, path, digest, **expected):
    evidence.check(path, digest)
    record = evidence.record(path)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Unexpected E2 evidence: {path}')
    return record


def compare(a, record, evidence):
    corpus = checked_corpus(a, evidence)
    ctx = canonical_rows(a, corpus, evidence)
    reference = load_truth(ctx, corpus, evidence)
    requests = [(int(i), int(start), int(end)) for i, start, end in zip(
        ctx.ids, ctx.origins, ctx.destinations, strict=True)]
    prompt_sha = corpus['domains'][a.domain]['pairing']['validation']['prefix_sha256']
    n = len(requests)
    d5_path, = [Path(path) for path in corpus['source_sha256']
                if Path(path).name == 'run.json'
                and Path(path).parent.name.startswith('stage3_e2_pilot10_porto_d5_regions_')]
    d5 = pinned_record(evidence, d5_path, corpus['source_sha256'][str(d5_path)],
                       kind='stage3_e2_pilot10_porto_d5_regions', status='completed',
                       city='porto', split='validation', seed=42, test_dispatch_allowed=False)
    name = f'{a.domain}_validation_routes.jsonl'
    baseline_ledger = d5_path.with_name(name)
    evidence.check(baseline_ledger, d5['output_sha256'][name])

    qwen = {}
    for representation, source, digest in a.qwen:
        if representation not in {'raw', 'factors'} or representation in qwen:
            raise ValueError('Supply each observed representation once')
        path = owned(source)
        score = pinned_record(evidence, path / 'run.json', digest, kind=KIND, status='completed',
                              operation='score', split='validation', seed=42, scope=record['route_scope'],
                              domain=a.domain, source_domain=a.source_domain, representation=representation,
                              requested=n, decode='graph', horizon=256, corpus_sha256=a.corpus_sha256,
                              conditions_sha256=a.conditions_sha256, validation_prompt_sha256=prompt_sha,
                              test_dispatch_allowed=False)
        ledger = path / 'route_scores.jsonl'
        evidence.check(ledger, score['route_scores_sha256'])
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        if [(row['traj_id'], row['origin'], row['destination']) for row in rows] != requests:
            raise ValueError('Qwen ledger differs from the frozen D5 VAL identities or endpoints')
        qwen[representation] = dict(rows=rows, score=score, sha256=digest)

    arms = (*BASELINES, *qwen)
    totals = {arm: Counter() for arm in arms}
    paired_exact = {arm: Counter() for arm in qwen}
    with baseline_ledger.open() as stream:
        for j, (line, (trip, start, end)) in enumerate(zip(stream, requests, strict=True)):
            baseline = json.loads(line)
            if (baseline['traj_id'], *baseline['public_od']) != (trip, start, end):
                raise ValueError('D5 baseline ledger differs from the frozen VAL identities or endpoints')
            target = reference[trip]
            if (target[0], target[-1]) != (start, end) or set(baseline['predicted']) != set(BASELINES):
                raise ValueError('Expected the same public OD reference and all four D5 baselines')
            routes = baseline['predicted'] | {arm: value['rows'][j]['route'] for arm, value in qwen.items()}
            scores = {arm: outcome_metrics(dict(route=route, origin=start, destination=end), target, ctx)
                      for arm, route in routes.items()}
            for arm in arms:
                if arm in qwen and scores[arm] != qwen[arm]['rows'][j]['metrics']:
                    raise ValueError('Re-scored row disagrees with certified Qwen metric ledger')
                totals[arm].update({key: value for key, value in scores[arm].items() if value is not None})
            for arm in qwen:
                ours, graph = scores[arm]['exact'], scores['graph_length_only']['exact']
                paired_exact[arm][('neither', 'graph_only', 'qwen_only', 'both')[ours * 2 + graph]] += 1

    metrics = {}
    for arm, t in totals.items():
        decoded = t['reached']
        metrics[arm] = dict(requested=n, decoded=decoded, exact=t['exact'], exact_over_all=t['exact'] / n,
                            legal_endpoints=t['valid_route'], road_occurrence_f1=t['road_f1'] / n,
                            directed_transition_f1=t['transition_f1'] / n,
                            route_length_mae_m_decoded=t['metres_mae'] / decoded if decoded else None,
                            road_count_mae_decoded=t['hop_mae'] / decoded if decoded else None)
        if arm in qwen:
            prior = qwen[arm]['score']['metrics']
            for key, value in metrics[arm].items():
                if key in prior and value is not None and not math.isclose(value, prior[key], abs_tol=1e-12):
                    raise ValueError(f'Full Qwen aggregate disagrees with certified score: {arm} {key}')
            metrics[arm]['mean_generated_tokens'] = prior['mean_generated_tokens']
    record.update(requested=n, prompt_sha256=prompt_sha, metrics=metrics, qwen_source_scores={
        arm: value['sha256'] for arm, value in qwen.items()}, exact_paired_against_graph={
        arm: {key: counts[key] for key in ('both', 'qwen_only', 'graph_only', 'neither')}
        for arm, counts in paired_exact.items()},
        cross_region_matched_graph_and_bigram=(a.domain != a.source_domain))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=REGIONS, required=True)
    p.add_argument('--source-domain', choices=REGIONS, required=True)
    for key in ('corpus', 'conditions', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--corpus-sha256', required=True)
    p.add_argument('--conditions-sha256', required=True)
    p.add_argument('--qwen', action='append', nargs=3, metavar=('REP', 'SCORE', 'SHA256'), required=True)
    a = p.parse_args()
    a.corpus, a.conditions, a.output = map(owned, (a.corpus, a.conditions, a.output))
    record = dict(kind='stage3_e2_pilot10_d5_qwen_comparison', status='running', seed=42,
                  split='validation', test_dispatch_allowed=False, domain=a.domain,
                  source_domain=a.source_domain, started_utc=utcnow(), git_revision=revision(),
                  route_scope='Route-only E2. No GPS decoding. Inference receives only static target map and public endpoints.',
                  gpu_hours=0, command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    evidence = Evidence()
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output / 'run.json', record)
    try:
        for path in (__file__, ROOT / 'uv.lock', ROOT / 'src/htp_reproduction/stage3_e2_pilot10_route_eval.py'):
            evidence.check(path)
        compare(a, record, evidence)
        evidence.recheck()
        record['status'] = 'completed'
    except Exception:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(source_sha256=evidence.hashes, finished_utc=utcnow())
        dump_json(a.output / 'run.json', record)


if __name__ == '__main__':
    main()
