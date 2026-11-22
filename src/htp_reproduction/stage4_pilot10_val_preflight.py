"""Fix H4 VAL inference budgets from TRAIN and physically replay every prompt."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_inference_core import GENERATION_POLICY, generation_capacity
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_schedule import ALL_TASKS
from .stage4_pilot10_od_corpus import VARIANTS, artifact_for
from .stage4_pilot10_val_inputs import ValidationPacket, model_inputs


CITIES = ('chengdu', 'porto')
GENERATE = ('given_route', 'origin_destination')
RANK = ('destination', 'next_road')
CLASSIFY = ('travel_type', 'congestion', 'abnormal_stop')
BATCH_SIZE = 16


def generation_bounds(packets):
    maxima = {task: {} for task in GENERATE}
    for (city, variant), packet in packets.items():
        slug = variant.lower().replace('-', '')
        paths = dict(
            given_route=artifact_for('stage2_tasks',
                f'stage2_{city}_{slug}_pilot10_given_route_corpus_seed42_attempt1') / 'run.json',
            origin_destination=artifact_for('stage4_tasks',
                f'stage4_{city}_{slug}_pilot10_od_corpus_seed42_20261122_attempt1') / 'run.json')
        for task, path in paths.items():
            packet.evidence.check(path, packet.record['source_sha256'][str(path)])
            source = json.loads(path.read_text())
            train = source['splits']['train']
            if (source['city'] != city or source['variant'] != variant or source['status'] != 'completed'
                    or source['test_dispatch_allowed'] is not False or train['status'] != 'completed'
                    or train['samples'] != source['counts']['train']):
                raise ValueError('Complete audited TRAIN task summary required for a shared generation cap')
            maxima[task][city + '/' + variant] = train['token_lengths']['target']['max']
    return maxima, {task: generation_capacity(list(per_arm.values())) for task, per_arm in maxima.items()}


def replay(packet, task, reserve):
    rows_seen = batches = total = 0
    for rows in packet.batches(task, BATCH_SIZE):
        tensors = model_inputs(rows, packet, reserve, 'cpu')
        if set(tensors) != {'input_ids', 'attention_mask', 'position_ids'}:
            raise ValueError('Only model prompt tensors may cross the VAL input boundary')
        mask = tensors['attention_mask'].bool()
        lengths = [r['prefix_tokens'] for r in rows]
        if (mask.sum(1).tolist() != lengths
                or tensors['position_ids'][:, -1].tolist() != [n - 1 for n in lengths]
                or tensors['input_ids'][mask].tolist() != [t for r in rows for t in r['input_ids']]
                or bool(torch.any(tensors['input_ids'][~mask] != packet.record['pad_token_id']))):
            raise ValueError('Actual VAL tensors do not preserve the exact left-padded prefix')
        batches += 1
        rows_seen += len(rows)
        total += sum(lengths)
    return dict(rows=rows_seen, batches=batches, input_tokens=total, reserved_output_tokens=reserve)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', nargs=2, metavar=('DIRECTORY', 'SHA256'), action='append', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('VAL tensor replay is CPU only')
    torch.set_num_threads(1)
    out = owned(a.output)
    r = dict(kind='stage4_pilot10_val_preflight', status='running', git_revision=revision(),
             seed=42, gpu_hours=0, test_dispatch_allowed=False, validation_model_calls=0,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             source_code_sha256={n: sha256(ROOT / n) for n in code_paths(__file__)})
    with out.open('x') as f:
        json.dump(r, f)
    try:
        packets = {}
        for directory, digest in a.packet:
            packet = ValidationPacket(directory, digest)
            key = packet.record['city'], packet.record['variant']
            if key in packets:
                raise ValueError('Only one VAL packet per city and variant')
            packets[key] = packet
        if set(packets) != {(c, v) for c in CITIES for v in VARIANTS}:
            raise ValueError('Both cities and all three E3 variants required for common budget')
        for city in CITIES:
            base = packets[(city, VARIANTS[0])].ids.tolist()
            if any(packets[(city, v)].ids.tolist() != base for v in VARIANTS):
                raise ValueError('City variants do not share the same frozen VAL requests')
        maxima, caps = generation_bounds(packets)
        reserve = {**caps, **dict.fromkeys(RANK, 1), **dict.fromkeys(CLASSIFY, 8)}
        r.update(train_target_maxima=maxima, fixed_reservation=reserve, batch_size=BATCH_SIZE,
                 protocol=dict(generation=GENERATION_POLICY, road_ranking='All static road IDs; stable ties by road ID',
                               classification='Unconstrained greedy answer; record invalid or capped results'),
                 arms={})
        for (city, variant), packet in packets.items():
            results = {task: replay(packet, task, reserve[task]) for task in ALL_TASKS}
            packet.evidence.recheck()
            arm = dict(packet=str(packet.root), packet_sha256=packet.digest, tasks=results,
                       files_sha256=packet.evidence.hashes)
            r['arms'][city + '/' + variant] = arm
            print(json.dumps(dict(city=city, variant=variant, tasks=results)), flush=True)
        if any(sha256(ROOT / n) != digest for n, digest in r['source_code_sha256'].items()):
            raise ValueError('VAL preflight source changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out, r)


if __name__ == '__main__':
    main()
