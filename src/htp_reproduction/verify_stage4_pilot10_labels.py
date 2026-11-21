"""Verify stage-four label files, rule outcomes and independent prefix identity joins."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_rhythm_labels import CONGESTION_SHARE, DIAGNOSTICS, TASKS, protocol
from .stage4_stop_topology import STOP_DURATION_S


def verify_rhythm(root, split, r, canonical, evidence):
    evidence.check(root / 'protocol.json', r['protocol_sha256'])
    if json.loads((root / 'protocol.json').read_text()) != protocol(r['city']):
        raise ValueError('Production and registered physical rules differ')
    name = split + '_labels.npz'
    file = root / name
    evidence.check(file, r['output_sha256'][name])
    with np.load(file, allow_pickle=False) as p:
        truth = p['labels']
        low = p['low_speed_time_share']
        d = p['stop_diagnostics']
        if (not np.array_equal(p['traj_ids'], canonical) or tuple(p['label_columns']) != TASKS
                or tuple(p['stop_diagnostic_columns']) != DIAGNOSTICS or low.shape != (len(canonical),)
                or truth.dtype != np.int8 or truth.shape != (len(canonical), 2)
                or d.shape != (len(canonical), len(DIAGNOSTICS))
                or np.isinf(low).any() or np.any((low < 0) | (low > 1))
                or not np.isfinite(d).all() or np.any(d < 0) or np.any(d[:, 1:] != d[:, 1:].astype(int))):
            raise ValueError('Rule inputs/support or task column metadata differs')
        derived = np.stack((np.where(np.isnan(low), -1, low > CONGESTION_SHARE),
                            np.where(d[:, 1] == 0, -1, d[:, 0] > STOP_DURATION_S)), axis=1)
        if not np.array_equal(derived, truth):
            raise ValueError('Labels differ from stored frozen rule evidence')
    summary = r['splits'][split]
    if summary['trips'] != len(canonical):
        raise ValueError('Run summary has a different population')
    for k, v in zip(TASKS, truth.T, strict=True):
        observed = {name: int((v == category).sum()) for name, category in
                    [('negative', 0), ('positive', 1), ('unobservable', -1)]}
        if any(summary['outcomes'][k][name] != n for name, n in observed.items()):
            raise ValueError('Label summary differs from real rows')
    return summary


def already_verified_prefix(city, variant, split, ids, view_digests, labels, adjacency, evidence):
    stem = f'stage2_{city}_{variant}_pilot10_prefix80_encoding'
    folder = ROOT / 'artifacts/stage2_encoded' / (stem + '_seed42_attempt1')
    terminal = ROOT / 'artifacts/checks' / (stem + '_terminal_seed42_attempt1.json')
    t = evidence.record(terminal)
    if (t.get('status') != 'passed' or t.get('kind') != 'stage2_pilot10_encoding_terminal_verification'
            or t.get('variant') != 'E3-' + variant[-1]
            or t.get('view') != 'prefix80' or t.get('seed') != 42 or t.get('city') != city
            or t.get('test_dispatch_allowed') is not False
            or Path(t['encoded']).resolve() != folder or t['counts'][split] != len(ids)):
        raise ValueError('Matching prefix arm lacks a passed independent encoding audit')
    evidence.check(folder / 'run.json', t['encoded_manifest_sha256'])
    r = json.loads((folder / 'run.json').read_text())
    covered = r.get('selected_unique_coverage')
    if (r.get('no_future_inputs') is not True or type(covered) is not int
            or covered != sum(t['counts'].values()) or r['counts'] != t['counts']):
        raise ValueError('Required prefix encoding identity or no-future-input proof is absent')
    pos = 0
    missing, no_candidate, present, reachable = (0,) * 4
    target_missing_prefix = prefix_matches = 0
    for i, info in enumerate(r['splits'][split]['chunks']):
        p = folder / split / f'chunk_{i:06d}.jsonl'
        if Path(info['path']).resolve() != p:
            raise ValueError('Unexpected independent prefix shard path')
        evidence.check(p, info['sha256'])
        rows = p.read_text().splitlines()
        if len(rows) != info['rows']:
            raise ValueError('Prefix shard count changed')
        for row in rows:
            d = json.loads(row)
            if (pos >= len(ids) or d['traj_id'] != ids[pos] or d['view'] != 'prefix80'
                    or d['selected_input_sha256'].encode('ascii') != view_digests[pos]):
                raise ValueError('Independent prefix and target ID or input fingerprint mismatch')
            target = int(labels[pos])
            if d['status'] == 'encoded' and d['route']:
                current = d['route'][-1]
                if type(current) is not int or not 0 <= current < len(adjacency):
                    raise ValueError('Encoded last prefix road outside static vocabulary')
                prefix_matches += 1
                if target >= 0:
                    present += 1
                    no_candidate += not adjacency[current]
                    reachable += target in adjacency[current]
            elif d['status'] == 'missing_match_input' and d['route'] is None:
                missing += 1
                target_missing_prefix += target >= 0
            else:
                raise ValueError('Unexpected prefix route state')
            pos += 1
    if pos != len(labels):
        raise ValueError('Did not join every frozen prefix row')
    return dict(requested=pos, prefix_matched=prefix_matches, prefix_match_failed=missing,
                reference_road_and_matched_prefix=present, reference_road_and_missing_prefix=int(target_missing_prefix),
                no_successor_from_matched_prefix=int(no_candidate), reference_road_reachable_from_prefix=int(reachable),
                reference_road_unreachable_from_prefix=int(present - reachable))


def verify_next(root, split, r, canonical, adjacent, evidence):
    file = root / (split + '_labels.npz')
    evidence.check(file, r['output_sha256'][file.name])
    with np.load(file, allow_pickle=False) as data:
        ids, view_hash, y, g = (data[k] for k in
            ('traj_ids', 'selected_input_sha256', 'road_ids', 'reference_transition_in_graph'))
    if (not np.array_equal(ids, canonical) or y.shape != ids.shape or view_hash.shape != ids.shape
            or y.dtype.kind != 'i' or view_hash.dtype != np.dtype('S64') or g.dtype != np.bool_
            or g.shape != ids.shape or np.any(y < -1) or np.any(y >= len(adjacent)) or np.any(g & (y < 0))):
        raise ValueError('Next-road target coverage or type differs')
    summary = r['splits'][split]
    if (summary['trips'], summary['no_later_road'], summary['native_transition_in_graph']) != (
            len(ids), int((y < 0).sum()), int(g.sum())):
        raise ValueError('Next-road target support differs from run summary')
    joins = [already_verified_prefix(r['city'], variant, split, ids, view_hash, y, adjacent, evidence)
             for variant in ('e3a', 'e3b', 'e3c')]
    if any(j != joins[0] for j in joins):
        raise ValueError('Stage2 tokenizer arms did not inherit the same matching inputs')
    return dict(target_summary=summary, independent_prefix_join=joins[0], verified_tokenizer_arms=['E3-a','E3-b','E3-c'])


def verify(root, kind, expected, evidence):
    record = evidence.record(root / 'run.json')
    city = record['city']
    rhythm = kind == 'rhythm'
    files = {'train_labels.npz', 'validation_labels.npz'}
    if rhythm:
        module = 'stage4_pilot10_rhythm_labels'
        files |= {'protocol.json', 'intersection_endpoints.npz'}
        population = record['population']
    else:
        module = 'stage4_pilot10_next_road'
        population = record['population_manifest']
    if (record.get('kind') != ('stage4_pilot10_rhythm_labels' if rhythm else 'stage4_pilot10_next_road_targets')
            or record.get('status') != 'completed' or record.get('phase') != 'completed'
            or record.get('seed') != 42 or record.get('test_dispatch_allowed') is not False
            or evidence.hashes[str(root / 'run.json')] != expected or set(record.get('output_sha256', {})) != files):
        raise ValueError('Own complete fixed-pilot label producer required')
    path = ROOT / 'src/htp_reproduction' / (module + '.py')
    code = set(code_paths(path))
    if rhythm:
        code.add('third_party/htp/stage4_evaluation.py')
        evidence.check(root / 'intersection_endpoints.npz', record['output_sha256']['intersection_endpoints.npz'])
    verify_code(record, evidence, paths=sorted(code))
    manifest = owned(population)
    hashes = record['source_sha256']
    evidence.check(manifest / 'run.json', hashes[str(manifest / 'run.json')])
    m = json.loads((manifest / 'run.json').read_text())
    if m.get('policy') != POLICY or m.get('city') != city:
        raise ValueError('Changed fixed population manifest')
    if not rhythm:
        graph = (Path(m['source_data']) / 'rn/edge_graph.csv').resolve()
        evidence.check(graph, hashes[str(graph)])
        arcs = pd.read_csv(graph, usecols=['from_edge_id','to_edge_id'])[['from_edge_id','to_edge_id']].to_numpy()
        adjacent = [set() for _ in range(record['num_roads'])]
        for a, b in arcs:
            adjacent[a].add(b)
    summary = {}
    for split in SPLITS:
        path = manifest / (split + '_traj_ids.npy')
        evidence.check(path, hashes[str(path.resolve())])
        canonical = np.load(path, allow_pickle=False)
        if rhythm:
            summary[split] = verify_rhythm(root, split, record, canonical, evidence)
        else:
            summary[split] = verify_next(root, split, record, canonical, adjacent, evidence)
    evidence.recheck()
    return city, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('rhythm','next_road'), required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--run-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    git, out = revision(), owned(a.output)
    if out.exists():
        raise FileExistsError(out)
    evidence = Evidence()
    city, stats = verify(owned(a.run), a.kind, a.run_sha256, evidence)
    record = dict(status='passed', city=city, verification_kind=a.kind, seed=42, gpu_hours=0, git_revision=git,
        source_run=str(owned(a.run)), source_run_sha256=a.run_sha256, source_sha256=evidence.hashes,
        verified_utc=datetime.now(timezone.utc).isoformat(), splits=stats,
        scope='Exact selected TRAIN/VAL labels and identities, preserved coverage. No fit, no model inference.',
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out, record)
    print(json.dumps(dict(city=city, kind=a.kind, status='passed', sha256=sha256(out), splits=stats)), flush=True)


if __name__ == '__main__':
    main()
