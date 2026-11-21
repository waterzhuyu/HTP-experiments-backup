"""Attach the five H4 understanding targets only after inference."""
import json

import numpy as np

from .stage2_destination import DestinationTargets
from .stage2_destination_evaluate import MATCH_STATUSES, evaluate_rows
from .stage2_pilot10_model_source import owned
from .stage4_pilot10_classification import class_scores
from .stage4_pilot10_joint_preflight import load_stage4_producer
from .stage4_pilot10_next_road import next_road_accuracy
from .stage4_pilot10_od_corpus import artifact_for
from .stage4_pilot10_u_source import (U_TASKS, audited_prefix, encoded_chunks, label_receipt, load_type_labels,
                                      read_label_split)


def destination_labels(corpus_record, proof, selected, city, variant, n_roads, evidence):
    reference = corpus_record['destination_reference']
    terminal = owned(reference['terminal'])
    evidence.check(terminal, proof[str(terminal)])
    verified = evidence.record(terminal)
    folder = owned(reference['path'])
    if (verified.get('kind') != 'stage2_pilot10_task_terminal_verification' or verified.get('status') != 'passed'
            or verified['city'] != city or verified['variant'] != variant or verified['task'] != 'destination'
            or verified['seed'] != 42 or verified['test_dispatch_allowed'] is not False
            or verified['corpus'] != str(folder) or verified['source_run_sha256'] != reference['source_run_sha256']):
        raise ValueError('Own authenticated destination task terminal required')
    evidence.check(folder / 'run.json', verified['source_run_sha256'])
    dest = json.loads((folder / 'run.json').read_text())
    labels = owned(dest['labels_artifact'])
    hashes = verified['verified_artifact_sha256']
    evidence.check(labels / 'run.json', hashes[str(labels / 'run.json')])
    record = evidence.record(labels / 'run.json')
    if (record.get('kind') != 'stage2_full_destination_labels' or record.get('status') != 'completed'
            or record['city'] != city or record['seed'] != 42 or record['num_roads'] != n_roads
            or dest['population_manifest'] != corpus_record['population_manifest']):
        raise ValueError('Destination label set differs from the frozen task population')
    truth = {}
    for split, requested in selected.items():
        path = labels / (split + '_labels.npz')
        evidence.check(path, hashes[str(path)])
        if hashes[str(path)] != record['output_sha256'][path.name]:
            raise ValueError('Destination label file fingerprint differs')
        with np.load(path, allow_pickle=False) as data:
            ids, roads = data['traj_ids'], data['road_ids']
            if (ids.shape != (record['counts'][split],) or ids.dtype.kind not in 'iu'
                    or np.any(ids[1:] <= ids[:-1]) or roads.shape != ids.shape or roads.dtype.kind not in 'iu'
                    or np.any(roads < 0) or np.any(roads >= n_roads)):
                raise ValueError('Destination label IDs or roads are invalid')
            index = np.searchsorted(ids, requested)
            if np.any(index >= len(ids)) or not np.array_equal(ids[index], requested):
                raise ValueError('Missing original destination label for a canonical request')
            truth[split] = roads[index]
            if split == 'validation':
                coords = data['lonlat'][index]
    name = 'road_midpoints_lonlat.npy'
    evidence.check(labels / name, record['output_sha256'][name])
    reps = np.load(labels / name, allow_pickle=False)
    if reps.shape != (n_roads, 2) or not np.isfinite(reps).all():
        raise ValueError('Finite complete static-road representatives required')
    support = np.bincount(truth['train'], minlength=n_roads)
    target = DestinationTargets('validation', selected['validation'], truth['validation'], coords).validate(n_roads)
    return target, reps, int(np.count_nonzero(support[target.road_ids] == 0))


def bind_understanding_labels(packet):
    e = packet.evidence
    city, variant = packet.record['city'], packet.record['variant']
    slug = variant.lower().replace('-', '')
    prefix = f'stage4_{city}_{slug}_pilot10_u_corpora_seed42_20261122_attempt1'
    verified = artifact_for('checks', prefix + '_verified.json')
    source, audit = load_stage4_producer(verified, packet.record['source_sha256'][str(verified)],
        'stage4_pilot10_understanding_corpora_verification', city, variant, e)
    proof = audit['source_sha256']
    population = owned(source['population_manifest'])
    selected = {}
    for split in ('train', 'validation'):
        ids_path = population / (split + '_traj_ids.npy')
        e.check(ids_path, proof[str(ids_path)])
        selected[split] = np.load(ids_path, allow_pickle=False)
    if not np.array_equal(packet.ids, selected['validation']):
        raise ValueError('Understanding targets use a different canonical VAL fold')
    labels = {}
    for name, stem, kind in (('next_road', 'next_road', 'next_road'), ('rhythm', 'rhythm_labels', 'rhythm')):
        receipt = artifact_for('checks', f'stage4_{city}_pilot10_{stem}_seed42_20261122_attempt1_verified.json')
        e.check(receipt, proof[str(receipt)])
        target, label_proof, producer = label_receipt(city, stem, kind, e)
        labels[name] = read_label_split(target, label_proof, producer, 'validation', packet.ids, e)
    type_path = owned(source['type_labels'])
    if source['type_labels_sha256'] != proof[str(type_path / 'run.json')]:
        raise ValueError('Type labels must be the original source verified with this corpus')
    classes, type_rows = load_type_labels(type_path, source['type_labels_sha256'], population, city, e)
    if not np.array_equal(type_rows['validation'][0], packet.ids):
        raise ValueError('Type labels use a different canonical VAL fold')
    n_roads = packet.record['num_roads']
    target, reps, unseen = destination_labels(source, proof, selected, city, variant, n_roads, e)
    encoded_dir, encoded, terminal = audited_prefix(city, variant, source['counts'], n_roads, e)
    e.check(terminal, proof[str(terminal)])
    rows = [row for chunk in encoded_chunks(encoded_dir, encoded, 'validation', e) for row in chunk]
    ids = np.asarray([row['traj_id'] for row in rows])
    hashes = np.asarray([row['selected_input_sha256'] for row in rows], dtype='S64')
    match = [row['match_status'] for row in rows]
    truth_next = labels['next_road']
    if (not np.array_equal(ids, packet.ids) or not np.array_equal(hashes, truth_next['selected_input_sha256'])
            or any(state not in MATCH_STATUSES for state in match)):
        raise ValueError('Next-road labels and independently cropped observations differ')
    truths = dict(travel_type=type_rows['validation'][1],
                  congestion=labels['rhythm']['labels'][:, 0], abnormal_stop=labels['rhythm']['labels'][:, 1])
    support = dict(destination=len(target.traj_ids), next_road=int(np.count_nonzero(truth_next['road_ids'] >= 0)),
                   **{task: int(np.count_nonzero(y >= 0)) for task, y in truths.items()})
    if any(packet.record['tasks'][t]['labeled_for_scoring'] != support[t] for t in U_TASKS):
        raise ValueError('VAL prompting coverage differs from the exact supported label denominator')
    return dict(destination=target, representatives=reps, train_unseen_destination_targets=unseen,
                next_road=truth_next, prefix_hashes=hashes, prefix_match=match, num_roads=n_roads,
                classes=dict(travel_type=classes, congestion=[0, 1], abnormal_stop=[0, 1]),
                classes_truth=truths, label_support=support)


def score_understanding(packet, predictions):
    """Score already-authenticated predictions. Never pass target arrays to Qwen."""
    if set(predictions) != set(U_TASKS):
        raise ValueError('All five understanding tasks require actual predictions')
    refs = bind_understanding_labels(packet)
    for task, rows in predictions.items():
        if [row['traj_id'] for row in rows] != packet.ids.tolist():
            raise ValueError('Each score requires the same complete validation identity order')
    destination = evaluate_rows([predictions['destination']], refs['destination'], refs['representatives'])
    destination['train_unseen_targets'] = refs['train_unseen_destination_targets']
    rows = predictions['next_road']
    if [row['match_status'] for row in rows] != refs['prefix_match']:
        raise ValueError('Predicted and independently encoded next-road match states differ')
    next_road = next_road_accuracy(refs['next_road'], packet.ids, refs['prefix_hashes'],
        [row['top_road_ids'] for row in rows], refs['num_roads'],
        np.asarray([state != 'matched' for state in refs['prefix_match']]))
    results = dict(destination=destination, next_road=next_road)
    for task, truths in refs['classes_truth'].items():
        results[task] = class_scores(packet.ids, truths, refs['classes'][task], predictions[task])
    packet.evidence.recheck()
    return results
