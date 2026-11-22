"""Audit given-route generation failures on an authenticated E3-b/c VAL run."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import takewhile
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_codec import parse_segments
from .stage2_generation_decode import InvalidGeneration, emitted_support
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import SOURCES, required
from .stage2_pilot10_task_corpus import verify_code
from .stage3_e5_pilot10_training import code_paths


ROUTE_FAILURE = 'invalid_interleaved_answer: Generated route differs from the given route condition'
ENVELOPE_FAILURE = 'invalid_interleaved_answer: Invalid trajectory envelope'
RAW = ('traj_id', 'answer_text', 'given_route', 'stopped_on_eos', 'hit_generation_cap', 'generated_tokens')
DECODED = ('traj_id', 'stopped_on_eos', 'hit_generation_cap', 'generated_tokens', 'status', 'failure_reason')


def rows(path, record, columns, evidence):
    for item in record['shards']:
        source = Path(item['path'])
        if source.parent != path/'predictions':
            raise ValueError('A prediction shard escaped its authenticated directory')
        digest = record['output_sha256'][str(source.relative_to(path))]
        if digest != item['sha256']:
            raise ValueError('Prediction shard fingerprints disagree')
        evidence.check(source, digest)
        table = pq.read_table(source, columns=list(columns))
        if table.num_rows != item['rows']:
            raise ValueError('Prediction shard count disagrees with the manifest')
        yield from table.to_pylist()


def summary(values):
    if not values:
        return None
    return dict(count=len(values), median=float(np.median(values)), mean=float(np.mean(values)),
                min=float(min(values)), max=float(max(values)))


def is_subsequence(short, long):
    rest = iter(long)
    return all(any(x == y for y in rest) for x in short)


def route_difference(expected, emitted):
    prefix = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(expected, emitted)))
    overlap = min(len(expected), len(emitted))
    if prefix == overlap:
        label = 'omitted_suffix' if len(emitted) < len(expected) else 'added_suffix'
    elif len(emitted) < len(expected) and is_subsequence(emitted, expected):
        label = 'other_pure_deletion'
    elif len(emitted) > len(expected) and is_subsequence(expected, emitted):
        label = 'other_pure_insertion'
    elif len(emitted) == len(expected):
        label = 'same_length_reordering' if Counter(emitted) == Counter(expected) else 'same_length_changed_roads'
    else:
        label = 'mixed_length_and_road_changes'
    return label, prefix


def width_bin(count):
    return next(tag for hi,tag in ((16, '1-16'),(32, '17-32'),(64, '33-64'),(512, '65-512')) if count <= hi)


def audit(args, evidence):
    score = evidence.record(args.score/'run.json')
    required(score, dict(kind='stage2_pilot10_portable_score', status='completed', seed=42,
        split='validation', task='given_route', data_fraction=.1, test_dispatch_allowed=False))
    verify_code(score, evidence, SOURCES)
    raw_path = owned(score['inference_run'])
    raw_file = raw_path/'run.json'
    evidence.check(raw_file, score['source_inference_run_sha256'])
    raw = evidence.record(raw_file)
    decoded_path = owned(args.decode)
    decoded_file = decoded_path/'run.json'
    evidence.check(decoded_file, score['source_decode_run_sha256'])
    decoded = evidence.record(decoded_file)
    verify_code(decoded, evidence, SOURCES)
    metrics_path = args.score/'metrics.json'
    evidence.check(metrics_path, score['metrics_sha256'])
    metrics = evidence.record(metrics_path)
    n = metrics['requested_samples']
    city, variant = score['city'],score['variant']
    if variant not in ('E3-b', 'E3-c'):
        raise ValueError('Only serialized-road layouts are applicable')
    pairing = dict(city=city,variant=variant,seed=42,task='given_route',split='validation',
                   status='completed',test_dispatch_allowed=False,completed_samples=n)
    required(raw, pairing)
    required(decoded, pairing | dict(source_inference_run_sha256=score['source_inference_run_sha256']))
    corpus_file = owned(raw['source_corpus'])/'run.json'
    evidence.check(corpus_file, raw['source_task_run_sha256'])
    num_roads = evidence.record(corpus_file)['num_roads']
    cadence = {'chengdu':10., 'porto':15.}[city]
    reasons, route_changes, envelope = Counter(), Counter(), Counter()
    widths, risks = Counter(), {}
    length_sets = {k:[] for k in ('decoded', 'route_mismatch', 'envelope', 'cap', 'other')}
    prefix, relative_prefix, emitted_width = [], [], []
    previous = -1
    seen = 0
    for prediction, output in zip(rows(raw_path,raw,RAW,evidence), rows(decoded_path,decoded,DECODED,evidence), strict=True):
        required(output, {k:prediction[k] for k in ('traj_id','stopped_on_eos','hit_generation_cap','generated_tokens')})
        if prediction['traj_id'] <= previous:
            raise ValueError('Expected canonical ordering with unique requested VAL IDs')
        previous = prediction['traj_id']
        seen += 1
        observed = {k:v for k,v in prediction.items() if k != 'generated_tokens'}
        try:
            emitted_support(observed, variant=variant,num_roads=num_roads,cadence_seconds=cadence)
        except InvalidGeneration as error:
            reason = str(error)
        else:
            reason = None
        if reason != output['failure_reason'] or output['status'] != ('decoded' if reason is None else 'invalid_generation'):
            raise ValueError('Token-only schema replay differs from the stored decoder outcome')
        width = len(prediction['given_route'])
        band = width_bin(width)
        widths[band] += 1
        if reason is None:
            label = 'decoded'
        else:
            reasons[reason] += 1
            if reason == ROUTE_FAILURE:
                label = 'route_mismatch'
                segments = parse_segments(prediction['answer_text'], variant=variant,num_roads=num_roads)
                generated = [road for seg in segments for road in seg.roads]
                kind, matched = route_difference(prediction['given_route'], generated)
                route_changes[kind] += 1
                prefix.append(matched)
                relative_prefix.append(matched/width)
                emitted_width.append(len(generated))
            elif reason == ENVELOPE_FAILURE:
                label = 'envelope'
                answer = prediction['answer_text']
                envelope['missing_open'] += int(not answer.startswith('<traj>'))
                envelope['missing_close'] += int(not answer.endswith('<end>'))
                envelope['non_token_text'] += int(''.join(re.findall(r'<[^>]+>', answer)) != answer)
            elif reason == 'generation_cap_without_eos':
                label = 'cap'
            else:
                label = 'other'
        length_sets[label].append(width)
        risks.setdefault(band, Counter())[label] += 1
    if seen != n or dict(reasons) != metrics['failure_reasons'] or n-sum(reasons.values()) != metrics['decoded_samples']:
        raise ValueError('Replay did not cover the complete frozen evaluation denominator')
    evidence.recheck()
    return dict(city=city,variant=variant,requested=n,decoded=metrics['decoded_samples'],
        failures=dict(reasons), failure_route_edit_types=dict(route_changes), envelope_flags=dict(envelope),
        route_mismatch_common_prefix_roads=summary(prefix), route_mismatch_given_route_fraction=summary(relative_prefix),
        route_mismatch_emitted_roads=summary(emitted_width), given_route_width_by_outcome={k:summary(v) for k,v in length_sets.items()},
        route_width_bands={k:{'requested':widths[k],**dict(risks[k])} for k in widths},
        source_score_sha256=sha256(args.score/'run.json'), source_decode_sha256=score['source_decode_run_sha256'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('score','decode','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    args.score,args.decode,args.output = map(owned,(args.score,args.decode,args.output))
    git = revision()
    evidence = Evidence()
    result = audit(args,evidence)
    args.output.touch(exist_ok=False)
    dump_json(args.output,dict(**result,kind='stage2_pilot10_given_route_failure_audit',status='completed',
        seed=42,git_revision=git,scope='Posthoc replay on original VAL. No fitting, new predictions, or test access.',
        source_sha256=evidence.hashes,source_code_sha256={n:sha256(ROOT/n) for n in code_paths(__file__)},
        finished_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
