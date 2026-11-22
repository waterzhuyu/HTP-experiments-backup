"""Train one matched E3′ arm on the selected Stage 2 layout and pilot10 TRAIN."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_train import (MicrobatchPolicy, atomic_torch_save, audit_single_trip_capacity,
                                   construct_model, geometry_bank, get_optimizer, get_scheduler,
                                   micro_groups, weighted_micro_loss, worker_init)
from .stage2_segments import road_blocks
from .stage3_e3prime_pilot10_model import ARMS, LAYOUTS, SpeedConditionedRQVAE, collate_pair
from .stage3_e3prime_pilot10_model_smoke import tensor_digest
from .stage3_e3prime_pilot10_pair import CODEBOOK_SIZES
from .stage3_e5_pilot10_training import code_paths, verify_code

KIND = 'stage3_e3prime_pilot10_training'
SEED, EPOCHS, RANK_BATCH, RANKS = 42, 100, 512, 4
SAVE_EPOCHS = (1, 25, 50, 75, 100)


def released_train_table(args, dataset, evidence):
    """Bind the independently checked table without reading any probe targets."""
    certificate = owned(args.prior_certificate)
    evidence.check(certificate, args.prior_certificate_sha256)
    receipt = evidence.record(certificate)
    root = owned(receipt['source_run'])
    record_path = root / 'run.json'
    evidence.check(record_path, receipt['source_run_sha256'])
    expected = dict(kind='stage3_e3prime_pilot10_prior_verification', status='passed',
                    city=args.city, seed=SEED)
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError('A verified frozen E3′ prior from the same city is required')
    prior = evidence.record(record_path)
    expected = dict(kind='stage3_e3prime_pilot10_speed_prior', status='completed',
                    phase='completed', city=args.city, seed=SEED, data_fraction=.1, policy=POLICY,
                    test_dispatch_allowed=False, population_manifest=str(dataset.manifest),
                    train_trips=len(dataset))
    if (any(prior.get(k) != v for k, v in expected.items())
            or receipt['split']['train']['trips'] != len(dataset)):
        raise ValueError('Prior and tokenizer must use the identical selected TRAIN population')
    entry = ROOT / 'src/htp_reproduction/stage3_e3prime_pilot10_prior.py'
    verify_code(prior, evidence, paths=sorted(set(code_paths(entry)) | {'third_party/htp/stage4_evaluation.py'}))
    path = root / 'train_prior.npz'
    keys = [record_path, path, dataset.manifest / 'run.json', dataset.manifest / 'train_traj_ids.npy']
    for key in keys:
        evidence.check(key, receipt['source_sha256'][str(key)])
    if (evidence.hashes[str(path)] != prior['fit_sha256']
            or evidence.hashes[str(path)] != prior['output_sha256'][path.name]):
        raise ValueError('Verified prior table digest differs from its original TRAIN fit')
    with np.load(path, allow_pickle=False) as payload:
        table = payload['typical_mps']
    if (table.shape != (receipt['moment_replay']['roads'], 96) or table.dtype != np.float32
            or not np.isfinite(table).all() or np.any((table < 1) | (table > 60))):
        raise ValueError('One finite typical speed per original road/time bin required')
    return table, receipt['source_run_sha256']


class PairedTrainingCollator:
    def __init__(self, city, variant, table, native, policy):
        self.city, self.variant, self.table, self.native, self.policy = city, variant, table, native, policy

    def __call__(self, rows):
        points, blocks, stats = [], [], []
        for row in rows:
            record = row['record']
            count = len(record['gps_seq'])
            if self.variant == 'E3-a':
                groups, width, supports = 1, count, (count + 7) // 8
            else:
                layout = road_blocks(record['path'], row['occurrence'], record['time_seq'], variant=self.variant)
                sizes = [item.count for item in layout if item.count]
                groups, width, supports = len(sizes), max(sizes), len(sizes)
            points.append(count)
            blocks.append(supports)
            stats.append((groups, width, len(record['path'])))
        batches = []
        for order in micro_groups(stats, self.policy):
            common, speeds = collate_pair([rows[i] for i in order], table=self.table,
                                         city=self.city, variant=self.variant, **self.native)
            batches.append(dict(inputs=common, speeds=speeds, points=sum(points[i] for i in order),
                                blocks=sum(blocks[i] for i in order)))
        return dict(microbatches=batches, points=sum(points), blocks=sum(blocks),
                    indices=np.asarray([row['raw_row'] for row in rows], dtype='<i8'))


def train_rank(model, group, ranks, arm, device):
    total_loss = 0.
    amp = device.type == 'cuda'
    for micro in group['microbatches']:
        batch = dict(micro['inputs'], speed=micro['speeds'][arm])
        batch = {name: value.to(device, non_blocking=amp) for name, value in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            output = model(**batch)
            loss = weighted_micro_loss(output, micro['points'], micro['blocks'],
                                       group['points'], group['blocks'], ranks)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite E3′ training loss')
        if (output['codes'].shape != (micro['blocks'], 4)
                or int(output['point_mask'].sum()) != micro['points']):
            raise ValueError('The paired model altered the original point or block support')
        loss.backward()
        total_loss += float(loss.detach())
    return total_loss


def fit(args, run, dataset, chosen, model, collator, config, device):
    output = args.output
    amp = device.type == 'cuda'
    epochs, rank_batch = (EPOCHS, RANK_BATCH) if amp else (1, 2)
    rng = torch.Generator()
    loader = DataLoader(chosen, batch_size=rank_batch, shuffle=True, generator=rng,
                        num_workers=2 if amp else 0, persistent_workers=amp, pin_memory=amp,
                        collate_fn=collator, worker_init_fn=worker_init, drop_last=False)
    source_indices = dataset.indices if amp else dataset.indices[chosen.indices]
    updates = math.ceil(len(loader) / RANKS)
    optimizer = get_optimizer(model.parameters(), config['optimizer'])
    scheduler = get_scheduler(optimizer, config['optimizer'])
    run.update(optimizer=dict(name=type(optimizer).__name__, defaults=optimizer.defaults,
                             schedule=config['optimizer']), resolved_rank_batch=rank_batch,
               planned_epochs=epochs, planned_optimizer_steps=updates * epochs,
               training_rows=len(chosen), selected_rows_sha256=hashlib.sha256(
                   np.asarray(source_indices, dtype='<i8').tobytes()).hexdigest())
    dump_json(output / 'run.json', run)
    step = 0
    with (output / 'epochs.jsonl').open('x') as epoch_log, (output / 'steps.jsonl').open('x') as step_log:
        for epoch in range(epochs):
            rng.manual_seed(SEED + epoch)
            scheduler.step(epoch)
            seen = np.zeros(len(dataset.raw_ids), dtype=bool)
            epoch_order = hashlib.sha256()
            epoch_points = epoch_blocks = 0
            batch_order, points, blocks, trips, loss = hashlib.sha256(), 0, 0, 0, 0.
            optimizer.zero_grad(set_to_none=True)
            for index, group in enumerate(loader):
                rows = group['indices']
                if len(np.unique(rows)) != len(rows) or seen[rows].any():
                    raise ValueError('Repeated selected TRAIN trip in an epoch')
                seen[rows] = True
                batch_order.update(rows.tobytes())
                epoch_order.update(rows.tobytes())
                trips += len(rows)
                points += group['points']
                blocks += group['blocks']
                ranks = min(RANKS, len(loader) - (index // RANKS) * RANKS)
                loss += train_rank(model, group, ranks, args.arm, device)
                if index % RANKS == RANKS - 1 or index + 1 == len(loader):
                    grad = torch.linalg.vector_norm(torch.stack(
                        [p.grad.norm() for p in model.parameters() if p.grad is not None]))
                    if not torch.isfinite(grad):
                        raise FloatingPointError('Nonfinite E3′ update gradient')
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    progress = dict(step=step, epoch=epoch + 1, ranks=ranks, trips=trips, points=points,
                                    nonempty_supports=blocks, row_order_sha256=batch_order.hexdigest(),
                                    lr=optimizer.param_groups[0]['lr'], loss=loss, gradient_norm=float(grad))
                    step_log.write(json.dumps(progress, allow_nan=False) + '\n')
                    step_log.flush()
                    epoch_points += points
                    epoch_blocks += blocks
                    if step <= 3 or step % 5 == 0:
                        run.update(optimizer_steps=step, progress=progress)
                        dump_json(output / 'run.json', run)
                        print(json.dumps(progress), flush=True)
                    batch_order, points, blocks, trips, loss = hashlib.sha256(), 0, 0, 0, 0.
            if int(seen.sum()) != len(chosen) or not seen[source_indices].all() or step != updates * (epoch + 1):
                raise ValueError('Epoch coverage or virtual-rank optimizer budget differs')
            histograms = [book.codebook_hit.detach().cpu().long().tolist() for book in model.backbone.rq_quant.codebooks]
            if any(sum(hits) != epoch_blocks for hits in histograms):
                raise ValueError('Every quantizer layer must visit every observed block')
            item = dict(epoch=epoch + 1, steps=step, trips=len(chosen), points=epoch_points,
                        nonempty_supports=epoch_blocks, row_order_sha256=epoch_order.hexdigest(), histograms=histograms)
            model.backbone.reset_codebook_hit()
            if item['epoch'] in SAVE_EPOCHS:
                checkpoint = output / 'checkpoints' / f'epoch_{item["epoch"]:03d}' / 'training.pt'
                checkpoint.parent.mkdir(parents=True, exist_ok=False)
                atomic_torch_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), completed_epochs=epoch + 1, optimizer_steps=step,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if amp else None,
                    shuffle_rng=rng.get_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state()), checkpoint)
                run.setdefault('checkpoints', []).append(dict(epoch=epoch + 1, path=str(checkpoint), sha256=sha256(checkpoint)))
            epoch_log.write(json.dumps(item, allow_nan=False) + '\n')
            epoch_log.flush()
            run.update(completed_epochs=epoch + 1, optimizer_steps=step, last_epoch=item)
            dump_json(output / 'run.json', run)
    final = output / 'model.pt'
    atomic_torch_save(model.state_dict(), final)
    run.update(model_sha256=sha256(final), journal_sha256={
        name: sha256(output / name) for name in ('epochs.jsonl', 'steps.jsonl')},
        trained_extra_columns_sha256=tensor_digest(dict(speed=model.speed_in.weight, prior=model.prior_in.weight)))


def execute(args, run):
    full = args.mode == 'pilot10'
    dataset = PilotNativeDataset(args.city, args.manifest, 'train')
    source = dataset.source
    config = source['cfg']
    if config['batch_size'] != RANK_BATCH or config['optimizer']['n_epochs'] != EPOCHS:
        raise ValueError('Exact Stage 2 100-epoch tokenizer configuration required')
    evidence = Evidence()
    table, prior = released_train_table(args, dataset, evidence)
    geo, lengths = geometry_bank(source)
    native = dict(mbr=config['mbr'], z_score=source['prepared']['normalization'], road_geo=geo, road_geo_lens=lengths)
    policy = MicrobatchPolicy()
    if full:
        run['capacity_preflight'] = audit_single_trip_capacity(dataset, args.variant, policy)
    collator = PairedTrainingCollator(args.city, args.variant, table, native, policy)
    chosen = dataset if full else Subset(dataset, np.linspace(0, len(dataset)-1, 16, dtype=np.int64).tolist())
    embedding = source['data'] / 'road_emb_128d.pt'
    evidence.check(embedding)
    emb = torch.load(embedding, map_location='cpu', weights_only=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    base, _ = construct_model(config, emb, args.variant)
    if tuple(base.rq_quant.n_embed) != CODEBOOK_SIZES:
        raise ValueError('The original four residual codebooks must be retained')
    model = SpeedConditionedRQVAE(base, args.variant)
    run.update(prior_run_sha256=prior, full_train_population=len(dataset),
               manifest_sha256=sha256(dataset.manifest / 'run.json'),
               model_initial_state_sha256=tensor_digest(model.state_dict()),
               resolved_model_config=config, train_normalization=native['z_score'],
               microbatch_policy=vars(policy), native_source_sha256=source['evidence'].hashes)
    with claim_gpus([args.gpu]) if full else nullcontext():
        started = time.monotonic()
        device = torch.device('cuda:0' if full else 'cpu')
        if full:
            run['launch_idle_recheck'] = idle_unreserved(args.gpu)
            torch.cuda.set_device(device)
            torch.cuda.manual_seed_all(SEED)
        run['device'] = torch.cuda.get_device_name(device) if full else 'cpu'
        model.to(device).train()
        try:
            fit(args, run, dataset, chosen, model, collator, config, device)
            if full:
                torch.cuda.synchronize()
        finally:
            run['gpu_hours'] = (time.monotonic() - started) / 3600. if full else 0.
    source['evidence'].recheck()
    evidence.recheck()
    run['prior_sources_sha256'] = evidence.hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    p.add_argument('--variant', choices=LAYOUTS, required=True)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--mode', choices=('engineering', 'pilot10'), required=True)
    p.add_argument('--gpu', type=int)
    for name in ('manifest', 'prior-certificate', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--prior-certificate-sha256', required=True)
    args = p.parse_args()
    full = args.mode == 'pilot10'
    if ((args.gpu is not None) != full or (full and args.gpu < 0)
            or os.environ.get('CUDA_VISIBLE_DEVICES') != (str(args.gpu) if full else '')):
        p.error('Use an explicit idle GPU for pilot10, or empty CUDA for CPU engineering')
    args.manifest, args.output = owned(args.manifest), owned(args.output)
    git = revision()
    torch.set_num_threads(2 if full else 1)
    paths = code_paths(__file__)
    args.output.mkdir(parents=True, exist_ok=False)
    run = dict(kind=KIND, status='running', git_revision=git, city=args.city, variant=args.variant,
               arm=args.arm, mode=args.mode, gpu=args.gpu, seed=SEED, data_fraction=.1,
               population_policy=POLICY, train_labels_read=False, validation_labels_read=False,
               test_dispatch_allowed=False, full_dispatch_allowed=False, formal_hypothesis_result=False,
               prior_certificate=str(owned(args.prior_certificate)),
               prior_certificate_sha256=args.prior_certificate_sha256,
               population_manifest=str(args.manifest), output=str(args.output),
               precision='BF16 autocast, FP32 parameters' if full else 'FP32',
               ranks_per_update=RANKS, source_code_sha256={name: sha256(ROOT/name) for name in paths},
               started_utc=datetime.now(timezone.utc).isoformat(),
               command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(args.output / 'run.json', run)
    try:
        execute(args, run)
        if any(sha256(ROOT/name) != digest for name, digest in run['source_code_sha256'].items()):
            raise ValueError('Training code changed between fitting and terminal')
        run['status'] = 'completed'
    except BaseException:
        run.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        run['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output / 'run.json', run)


if __name__ == '__main__':
    main()
