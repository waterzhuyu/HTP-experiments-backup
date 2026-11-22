"""Authenticate both trained E3′ arms and evaluate the matched pilot10 experiment."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import torch

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_train import construct_model, geometry_bank
from .stage2_segments import road_blocks
from . import stage3_e3prime_pilot10_rhythm_probe as rhythm_probe
from .stage3_e3prime_pilot10_eval import collect_split, compare_splits
from .stage3_e3prime_pilot10_eval_engineering import snapshot
from .stage3_e3prime_pilot10_model import ARMS, LAYOUTS, SpeedConditionedRQVAE
from .stage3_e3prime_pilot10_model_smoke import tensor_digest
from .stage3_e3prime_pilot10_pair import CODEBOOK_SIZES
from .stage3_e3prime_pilot10_source import load_prior
from . import stage3_e3prime_pilot10_train as training
from .stage3_e5_pilot10_training import code_paths, verify_code


def require(record, expected):
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError('Unexpected paired artifact field: ' + key)


def journal(root, record, name, evidence):
    path = root / name
    evidence.check(path, record['journal_sha256'][name])
    return [json.loads(line) for line in path.read_text().splitlines()]


def physical_pop(dataset, positions, variant):
    counts = np.empty((len(positions), 2), dtype=np.int64)
    for i, index in enumerate(positions):
        item = dataset[int(index)]
        row = item['record']
        points = len(row['gps_seq'])
        if variant == 'E3-a':
            blocks = (points + 7) // 8
        else:
            layout = road_blocks(row['path'], item['occurrence'], row['time_seq'], variant=variant)
            blocks = sum(block.count > 0 for block in layout)
        counts[i] = [points, blocks]
    return counts


def train_order(n, epoch, workers):
    rng = torch.Generator().manual_seed(training.SEED + epoch)
    # The initial DataLoader iterator draws a base seed. Later persistent
    # workers reuse theirs; the explicitly reseeded RandomSampler does not.
    if epoch == 0 or not workers:
        torch.empty((), dtype=torch.int64).random_(generator=rng)
    return torch.randperm(n, generator=rng).numpy()


def replay_journals(root, record, dataset, positions, counts, evidence):
    full = record['mode'] == 'pilot10'
    epochs, rank = (training.EPOCHS, training.RANK_BATCH) if full else (1, 2)
    effective = rank * training.RANKS
    selected = np.asarray(dataset.indices[positions], dtype='<i8')
    count = math.ceil(len(selected) / effective) * epochs
    require(record, dict(completed_epochs=epochs, planned_epochs=epochs, planned_optimizer_steps=count,
        optimizer_steps=count, resolved_rank_batch=rank, ranks_per_update=training.RANKS,
        training_rows=len(selected), full_train_population=len(dataset),
        selected_rows_sha256=hashlib.sha256(selected.tobytes()).hexdigest()))
    steps = journal(root, record, 'steps.jsonl', evidence)
    epoch_log = journal(root, record, 'epochs.jsonl', evidence)
    if len(steps) != count or len(epoch_log) != epochs or record['last_epoch'] != epoch_log[-1]:
        raise ValueError('Incomplete matched training journal')
    slot = 0
    for epoch, report in enumerate(epoch_log):
        order = train_order(len(selected), epoch, full)
        for start in range(0, len(order), effective):
            part = order[start:start + effective]
            n = len(part)
            point_count, supports = counts[part].sum(0)
            require(steps[slot], dict(step=slot + 1, epoch=epoch + 1, ranks=math.ceil(n / rank),
                trips=n, points=int(point_count), nonempty_supports=int(supports),
                row_order_sha256=hashlib.sha256(selected[part].tobytes()).hexdigest()))
            if not np.isfinite([steps[slot][k] for k in ('loss', 'gradient_norm', 'lr')]).all():
                raise ValueError('Nonfinite recorded physical update')
            slot += 1
        require(report, dict(epoch=epoch + 1, steps=slot, trips=len(selected), points=int(counts[:,0].sum()),
            nonempty_supports=int(counts[:,1].sum()),
            row_order_sha256=hashlib.sha256(selected[order].tobytes()).hexdigest()))
        hist = report['histograms']
        if (tuple(map(len, hist)) != CODEBOOK_SIZES or
                any(any(h < 0 for h in level) or sum(level) != report['nonempty_supports'] for level in hist)):
            raise ValueError('Training histograms must account for every original support')
    expected_epochs = training.SAVE_EPOCHS if full else (1,)
    if tuple(c['epoch'] for c in record['checkpoints']) != expected_epochs:
        raise ValueError('Required E3′ epoch checkpoints are missing')
    for meta in record['checkpoints']:
        p = root / 'checkpoints' / f'epoch_{meta["epoch"]:03d}' / 'training.pt'
        if str(p) != meta['path']:
            raise ValueError('Checkpoint recording path differs')
        evidence.check(p, meta['sha256'])
    return steps, Path(record['checkpoints'][-1]['path'])


def restore(root, record, checkpoint, config, embedding, evidence):
    torch.manual_seed(training.SEED)
    base, _ = construct_model(config, embedding, record['variant'])
    model = SpeedConditionedRQVAE(base, record['variant'])
    if tensor_digest(model.state_dict()) != record['model_initial_state_sha256']:
        raise ValueError('Initial weights cannot be replayed from the paired seed')
    final = root / 'model.pt'
    evidence.check(final, record['model_sha256'])
    state = torch.load(final, map_location='cpu', weights_only=True)
    last = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (last['completed_epochs'] != record['completed_epochs'] or last['optimizer_steps'] != record['optimizer_steps']
            or state.keys() != last['model'].keys()
            or any(not torch.equal(value, last['model'][name]) for name, value in state.items())):
        raise ValueError('Exported tokenizer must equal the final epoch checkpoint')
    model.load_state_dict(state, strict=True)
    if (any(not torch.isfinite(parameter).all() for parameter in model.parameters())
            or tensor_digest(dict(speed=model.speed_in.weight, prior=model.prior_in.weight))
                 != record['trained_extra_columns_sha256']):
        raise ValueError('Tokenizer weights differ from the training terminal')
    return model.eval().requires_grad_(False)


def execute(args, run, evidence):
    root = {arm: owned(getattr(args, arm)) for arm in ARMS}
    records = {}
    for arm, path in root.items():
        manifest = path / 'run.json'
        evidence.check(manifest, getattr(args, arm + '_sha256'))
        records[arm] = record = evidence.record(manifest)
        require(record, dict(kind=training.KIND, status='completed', arm=arm, seed=training.SEED,
            output=str(path), population_policy=POLICY, data_fraction=.1,
            test_dispatch_allowed=False, validation_labels_read=False, train_labels_read=False))
        verify_code(record, evidence, paths=code_paths(training.__file__))
    a, r = (records[arm] for arm in ARMS)
    common = ('city', 'variant', 'mode', 'device', 'precision', 'population_manifest', 'manifest_sha256',
              'prior_run_sha256', 'prior_certificate', 'prior_certificate_sha256', 'optimizer',
              'model_initial_state_sha256', 'microbatch_policy', 'resolved_model_config',
              'train_normalization', 'native_source_sha256', 'source_code_sha256', 'prior_sources_sha256')
    require(r, {k: a[k] for k in common})
    city, variant, mode = a['city'], a['variant'], a['mode']
    if city not in ('chengdu', 'porto') or variant not in LAYOUTS or mode not in ('engineering', 'pilot10'):
        raise ValueError('Two verified E3′ training arms for one pilot10 layout required')
    full = mode == 'pilot10'
    if args.gpu is not None and not full:
        raise ValueError('Engineering comparisons run on CPU')
    manifest = owned(a['population_manifest'])
    train = PilotNativeDataset(city, manifest, 'train')
    source = train.source
    if (a['train_normalization'] != source['prepared']['normalization']
            or a['resolved_model_config'] != source['cfg'] or a['native_source_sha256'] != source['evidence'].hashes
            or sha256(manifest / 'run.json') != a['manifest_sha256']):
        raise ValueError('Trainer and evaluator native sources differ')
    positions = np.arange(len(train)) if full else np.linspace(0, len(train)-1, 16, dtype=np.int64)
    counts = physical_pop(train, positions, variant)
    cert = owned(a['prior_certificate'])
    evidence.check(cert, a['prior_certificate_sha256'])
    proof = evidence.record(cert)
    table, labels, _, pinned = load_prior(proof['source_run'], city=city, sha256=a['prior_run_sha256'],
                                          manifest=manifest)
    for path, digest in pinned.items():
        evidence.check(path, digest)
    embedding_path = (source['data'] / 'road_emb_128d.pt').resolve()
    evidence.check(embedding_path, a['prior_sources_sha256'][str(embedding_path)])
    emb = torch.load(embedding_path, map_location='cpu', weights_only=True)
    models, journals = {}, {}
    for arm in ARMS:
        record = records[arm]
        journals[arm], checkpoint = replay_journals(root[arm], record, train, positions, counts, evidence)
        models[arm] = restore(root[arm], record, checkpoint, source['cfg'], emb, evidence)
    shared = ('step','epoch','ranks','trips','points','nonempty_supports','row_order_sha256','lr')
    if any(any(x[k] != y[k] for k in shared) for x,y in zip(*journals.values(), strict=True)):
        raise ValueError('Physical training order and score denominators must match')
    run.update(city=city, variant=variant, training_mode=mode, matched_optimizer_steps=len(journals['absolute']),
               prior_run_sha256=a['prior_run_sha256'], manifest_sha256=a['manifest_sha256'],
               certified_training_modes={arm: dict(output=str(root[arm]), run_sha256=getattr(args, arm+'_sha256'),
                   model_sha256=records[arm]['model_sha256']) for arm in ARMS},
               engineering_only=not full, matched_training_device=a['device'])
    dump_json(args.output / 'run.json', run)
    val = PilotNativeDataset(city, manifest, 'validation')
    bank, lens = geometry_bank(source)
    roads = pd.read_csv(source['data'] / 'rn/edge_info.csv')
    native = dict(mbr=source['cfg']['mbr'], z_score=a['train_normalization'], road_geo=bank, road_geo_lens=lens)
    splits = dict(train=(train, labels['train']), validation=(val, labels['validation']))
    rhythm = rhythm_probe.read_targets(city, manifest, a['prior_run_sha256'], labels, evidence) if args.rhythm_probes else None
    requested = {}
    with claim_gpus([args.gpu]) if args.gpu is not None else nullcontext():
        if args.gpu is not None:
            run['launch_idle_recheck'] = idle_unreserved(args.gpu)
            torch.cuda.set_device(0)
        device = torch.device('cuda:0' if args.gpu is not None else 'cpu')
        for model in models.values():
            model.to(device)
        results = {}
        for name, (items, labels_for_split) in splits.items():
            if not full:
                items, labels_for_split = snapshot(items, labels_for_split, 64 if name == 'train' else 32)
            requested[name] = labels_for_split['traj_ids']

            def progress(done, total):
                run['progress'] = dict(split=name, processed=done, requested=total)
                dump_json(args.output / 'run.json', run)
                print(f'{name}: {done}/{total}', flush=True)
            results[name] = collect_split(models, items, labels_for_split, city=city, variant=variant,
                table=table['typical_mps'], native=native, roads=roads, validation=name == 'validation', progress=progress)
    metrics = compare_splits(results['train'], results['validation'])
    if rhythm is not None:
        metrics['rhythm_probes'] = rhythm_probe.evaluate(results, rhythm, requested)
    dump_json(args.output / 'metrics.json', metrics)
    source['evidence'].recheck()
    val.source['evidence'].recheck()
    run.update(metrics_sha256=sha256(args.output / 'metrics.json'), h3_gate=metrics['gate'],
               population=metrics['population'], formal_hypothesis_result=full)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ARMS:
        p.add_argument('--' + field, type=Path, required=True)
        p.add_argument('--' + field + '-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int)
    p.add_argument('--rhythm-probes', action='store_true', help='Score the frozen congestion and abnormal-stop labels')
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != ('' if args.gpu is None else str(args.gpu)):
        p.error('Explicit CUDA visibility required')
    git = revision()
    torch.set_num_threads(1)
    args.output = owned(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {path: sha256(ROOT / path) for path in code_paths(__file__)}
    run = dict(kind='stage3_e3prime_pilot10_paired_evaluation', status='running', seed=42, data_fraction=.1,
               test_dispatch_allowed=False, formal_hypothesis_result=False, gpu=args.gpu,
               git_revision=git, source_code_sha256=hashes, started_utc=datetime.now(timezone.utc).isoformat(),
               command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(args.output / 'run.json', run)
    evidence = Evidence()
    try:
        execute(args, run, evidence)
        evidence.recheck()
        if any(sha256(ROOT/name) != digest for name, digest in hashes.items()):
            raise ValueError('Evaluator code changed while running')
        run.update(status='completed', source_sha256=evidence.hashes)
    except BaseException:
        run.update(status='failed', formal_hypothesis_result=False, error=traceback.format_exc())
        raise
    finally:
        run['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output / 'run.json', run)


if __name__ == '__main__':
    main()
