"""Pilot10 Stage2 tokenizer training, seed42 and virtual-rank loss.

Preserves 4x512 logical trips/update while microbatching only for memory. Each
logical rank uses point-weighted reconstruction and block-weighted RQ, then the
four rank objectives are averaged as in the original four-GPU trainer. Tail
trips are used once (no DDP duplicates). Fixed manifest selects whole trips. No TEST or automatic full-data promotion.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shlex
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, UPSTREAM, dump_json, load_upstream, revision, sha256
from .gpu_guard import claim_gpus
from .stage2_gpu_check import idle
from .stage2_native_data import collate_native
from .stage234_pilot10 import PilotNativeDataset, POLICY
from .stage2_rqvae import Stage2BlockRQVAE
from .stage2_segments import road_blocks
from .stage2_vector_check import geometry_bank

load_upstream()
from model.rqvae import RQVAE
from utils import get_optimizer, get_scheduler


@dataclass(frozen=True)
class MicrobatchPolicy:
    max_trips: int = 64
    max_padded_points: int = 32768
    max_cross_pairs: int = 8000000
    max_self_pairs: int = 4000000
    max_road_pairs: int = 2000000

    def fits(self, stats):
        n = len(stats)
        blocks = sum(s[0] for s in stats)
        width = max(s[1] for s in stats)
        roads = max(s[2] for s in stats)
        return (n <= self.max_trips and blocks * width <= self.max_padded_points
            and blocks * width * roads <= self.max_cross_pairs
            and blocks * width * width <= self.max_self_pairs
            and n * roads * roads <= self.max_road_pairs)


def micro_groups(stats, policy):
    """Keep all logical-rank trips; sort only within rank to limit padding.

    stats=(nonempty blocks, max points/block, number of route occurrences).
    Stable sorting and greedy packing affect dropout order, not loss weights.
    """
    order = sorted(range(len(stats)), key=lambda i: (-stats[i][1], -stats[i][2], i))
    result, group = [], []
    for i in order:
        if not policy.fits([stats[i]]):
            raise ValueError('One trip exceeds declared resource policy; do not drop it')
        if group and not policy.fits([stats[j] for j in [*group, i]]):
            result.append(group); group = []
        group.append(i)
    if group: result.append(group)
    return result


def weighted_micro_loss(out, points, blocks, total_points, total_blocks, virtual_ranks):
    if min(points, blocks, total_points, total_blocks, virtual_ranks) < 1:
        raise ValueError('Nonempty microbatch/rank denominators required')
    if points > total_points or blocks > total_blocks:
        raise ValueError('Microbatch exceeds logical rank denominator')
    return (out['recon_loss'] * (points / total_points)
            + out['quant_loss'] * (blocks / total_blocks)) / virtual_ranks


def audit_single_trip_capacity(dataset, variant, policy):
    maxima = np.zeros(4, dtype=np.int64)
    for i in range(len(dataset)):
        row = dataset[i]
        occ = np.asarray(row['occurrence'])
        sizes = np.diff(np.r_[0, np.flatnonzero(np.diff(occ)) + 1, len(occ)])
        blocks = 1 if variant == 'E3-a' else (int(np.sum((sizes + 7) // 8)) if variant == 'E3-b' else len(sizes))
        width = len(occ) if variant == 'E3-a' else (min(8, int(sizes.max())) if variant == 'E3-b' else int(sizes.max()))
        roads = len(row['record']['path'])
        if not policy.fits([(blocks, width, roads)]):
            raise ValueError('Declared memory policy cannot accommodate raw row ' + str(row['raw_row']))
        maxima = np.maximum(maxima, [blocks * width, blocks * width * roads, blocks * width**2, roads**2])
    return dict(rows=len(dataset), all_trips_fit_individually=True,
                maximum_single_trip_costs=dict(zip(['padded_points','cross_pairs','self_pairs','road_pairs'], maxima.tolist())))


class TrainingCollator:
    def __init__(self, variant, mbr, normalization, bank, bank_lengths, policy):
        self.variant, self.mbr, self.normalization = variant, mbr, normalization
        self.bank, self.bank_lengths, self.policy = bank, bank_lengths, policy

    def __call__(self, rows):
        stats, point_counts, quant_counts = [], [], []
        for row in rows:
            record = row['record']; n = len(record['gps_seq'])
            if self.variant == 'E3-a':
                stats.append((1, n, len(record['path'])))
                quant_counts.append((n+7)//8)
            else:
                blocks = road_blocks(record['path'], row['occurrence'], record['time_seq'], variant=self.variant)
                counts = [b.count for b in blocks if b.count]
                stats.append((len(counts), max(counts), len(record['path'])))
                quant_counts.append(len(counts))
            point_counts.append(n)
        batches = []
        for ids in micro_groups(stats, self.policy):
            data = collate_native([rows[i] for i in ids],
                variant='E3-c' if self.variant == 'E3-a' else self.variant,
                mbr=self.mbr, z_score=self.normalization, road_geo=self.bank,
                road_geo_lens=self.bank_lengths)['model_inputs']
            if self.variant == 'E3-a':
                data = dict(x=data['x'], lens=data['lengths'], road_seq=data['road_seq'],
                    road_gps=data['road_gps'], road_gps_len=data['road_gps_len'],
                    road_percent=data['target_percent'], dxy=data['target_dxy'])
            batches.append(dict(inputs=data, points=sum(point_counts[i] for i in ids),
                blocks=sum(quant_counts[i] for i in ids), trips=len(ids)))
        return dict(microbatches=batches, total_points=sum(point_counts),
            total_blocks=sum(quant_counts), raw_rows=[r['raw_row'] for r in rows])


def worker_init(worker_id):
    torch.set_num_threads(1)


def atomic_torch_save(obj, path):
    path = Path(path)
    if path.exists(): raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def construct_model(cfg, embedding, variant):
    base = RQVAE(cfg, embedding)
    if base.encoder.num_resolution != 3:
        raise ValueError('Expected original encoder with three actual downsampling modules')
    return base, base if variant == 'E3-a' else Stage2BlockRQVAE(base)


def execute(args, record):
    record['initial_idle'] = idle(args.gpu)
    dataset = PilotNativeDataset(args.city, args.manifest, 'train')
    source = dataset.source
    cfg = source['cfg']
    if cfg['batch_size'] != 512 or cfg['optimizer']['n_epochs'] != 100:
        raise ValueError('Expected original batch512/100epoch budget')
    bank, bank_lengths = geometry_bank(source)
    policy = MicrobatchPolicy()
    record['capacity_preflight'] = audit_single_trip_capacity(dataset, args.variant, policy)
    collator = TrainingCollator(args.variant, cfg['mbr'], source['prepared']['normalization'], bank, bank_lengths, policy)
    # Set seeds immediately before original module construction; no warm start
    # from the completed baseline or the two-step engineering checkpoint.
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    emb = torch.load(source['data'] / 'road_emb_128d.pt', map_location='cpu', weights_only=True)
    base, wrapper = construct_model(cfg, emb, args.variant)
    initial_encoder = base.encoder.conv_in.weight.detach().clone()
    initial_book = base.rq_quant.codebooks[0].codebook.weight.detach().clone()
    record.update(training_dataset_rows=len(dataset), pilot_train_population_verified=len(dataset), population_manifest=str(dataset.manifest),
        population_manifest_sha256=sha256(dataset.manifest/'run.json'), population_policy=POLICY,
        data_source_sha256=source['evidence'].hashes, resolved_model_config=cfg,
        train_normalization=source['prepared']['normalization'], microbatch_policy=vars(policy),
        road_embedding_sha256=sha256(source['data'] / 'road_emb_128d.pt'),
        model_parameters=sum(p.numel() for p in base.parameters()),
        model_state_tensors=len(base.state_dict()),
        initialization='Original RQVAE constructor seed42; original Node2Vec road embeddings; no RQ warm start',
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark)
    record['launch_idle_recheck'] = idle(args.gpu)
    torch.cuda.manual_seed_all(42)
    model = wrapper.train().cuda()
    optimizer = get_optimizer(model.parameters(), cfg['optimizer'])
    scheduler = get_scheduler(optimizer, cfg['optimizer'])
    record['optimizer'] = dict(type=type(optimizer).__name__, defaults=optimizer.defaults,
        schedule=cfg['optimizer'], gradient_clipping=None)
    record['initial_encoder_sha256'] = __import__('hashlib').sha256(initial_encoder.numpy().tobytes()).hexdigest()
    record['initial_codebook_sha256'] = __import__('hashlib').sha256(initial_book.numpy().tobytes()).hexdigest()
    shuffle = torch.Generator()
    loader = DataLoader(dataset, batch_size=512, shuffle=True, generator=shuffle,
        num_workers=2, persistent_workers=True, prefetch_factor=2, pin_memory=True,
        collate_fn=collator, worker_init_fn=worker_init, drop_last=False)
    total_ranks = len(loader)
    step = 0
    gpu_started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    record['expected_optimizer_steps'] = math.ceil(total_ranks / 4) * 100
    dump_json(args.output / 'run.json', record)
    for epoch in range(100):
        shuffle.manual_seed(42 + epoch)
        scheduler.step(epoch)
        seen = np.zeros(len(dataset.raw_ids), dtype=bool)
        metrics = []
        micro_count = 0
        epoch_started = time.monotonic()
        accumulated = dict(loss=0., recon_loss=0., quant_loss=0., points=0, blocks=0, trips=0)
        optimizer.zero_grad(set_to_none=True)
        for rank_index, group in enumerate(loader):
            ids = np.asarray(group['raw_rows'], dtype=np.int64)
            if len(np.unique(ids)) != len(ids) or seen[ids].any():
                raise AssertionError('Repeated TRAIN trip within epoch')
            seen[ids] = True
            virtual_ranks = min(4, total_ranks - (rank_index // 4) * 4)
            for micro in group['microbatches']:
                batch = {k:v.cuda(non_blocking=True) for k,v in micro['inputs'].items()}
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model(**batch)
                    loss = weighted_micro_loss(out, micro['points'], micro['blocks'],
                        group['total_points'], group['total_blocks'], virtual_ranks)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                accumulated['loss'] += float(loss.detach())
                accumulated['recon_loss'] += float(out['recon_loss'].detach()) * micro['points'] / group['total_points'] / virtual_ranks
                accumulated['quant_loss'] += float(out['quant_loss'].detach()) * micro['blocks'] / group['total_blocks'] / virtual_ranks
                for key in ['points', 'blocks', 'trips']: accumulated[key] += micro[key]
                micro_count += 1
                del out, loss, batch
            if rank_index % 4 == 3 or rank_index == total_ranks - 1:
                norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
                if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                metrics.append(accumulated.copy())
                progress = dict(epoch=epoch + 1, optimizer_steps=step, rank_batches_processed=rank_index + 1,
                    rank_batches_in_epoch=total_ranks, unique_trips_in_epoch=int(seen.sum()),
                    microbatches_in_epoch=micro_count, gradient_norm=float(norm),
                    lr=optimizer.param_groups[0]['lr'], **accumulated)
                if step <= 3 or step % 5 == 0:
                    record.update(optimizer_steps=step, progress=progress,
                        gpu_seconds=time.monotonic() - gpu_started,
                        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
                    dump_json(args.output / 'run.json', record)
                    print(json.dumps(progress), flush=True)
                accumulated = dict(loss=0., recon_loss=0., quant_loss=0., points=0, blocks=0, trips=0)
        if int(seen.sum()) != len(dataset) or not seen[dataset.indices].all():
            raise AssertionError('Epoch did not cover exact selected 10% TRAIN')
        torch.cuda.synchronize()
        hits = [b.codebook_hit.detach().cpu().tolist() for b in base.rq_quant.codebooks]
        base.reset_codebook_hit()
        report = dict(epoch=epoch + 1, optimizer_steps=step, exact_unique_trips=len(dataset),
            microbatches=micro_count, epoch_seconds=time.monotonic() - epoch_started,
            lr=optimizer.param_groups[0]['lr'],
            **{k:float(np.mean([m[k] for m in metrics])) for k in ['loss','recon_loss','quant_loss']})
        checkpoint = args.output / 'checkpoints' / f'epoch_{epoch+1:03d}'
        checkpoint.mkdir(parents=True, exist_ok=False)
        atomic_torch_save(dict(model=base.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state(),
            shuffle_rng=shuffle.get_state(), next_epoch=epoch + 1, optimizer_steps=step,
            source_code_sha256=record['source_code_sha256'], data_source_sha256=record['data_source_sha256']), checkpoint / 'training.pt')
        dump_json(checkpoint / 'complete.json', dict(**report, checkpoint_sha256=sha256(checkpoint / 'training.pt'), codebook_hits=hits))
        with (args.output / 'epochs.jsonl').open('a') as f: f.write(json.dumps(report) + '\n')
        record.update(completed_epochs=epoch + 1, optimizer_steps=step, last_epoch=report,
            latest_checkpoint=str(checkpoint), gpu_seconds=time.monotonic() - gpu_started,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        dump_json(args.output / 'run.json', record)
        print(json.dumps(dict(epoch_complete=report)), flush=True)
    atomic_torch_save(base.state_dict(), args.output / 'model.pt')
    record.update(status='completed', checkpoint_sha256=sha256(args.output / 'model.pt'),
        encoder_max_update=float((base.encoder.conv_in.weight.detach().cpu()-initial_encoder).abs().max()),
        first_codebook_max_update=float((base.rq_quant.codebooks[0].codebook.weight.detach().cpu()-initial_book).abs().max()))
    source['evidence'].recheck()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--city', choices=['chengdu', 'porto'], required=True)
    p.add_argument('--variant', choices=['E3-a', 'E3-b', 'E3-c'], required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rev = revision(); start = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('Explicit single physical GPU visibility required')
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT/'artifacts'): raise ValueError('Output must stay in remote artifacts')
    args.output.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT/'src/htp_reproduction/stage2_encoder.py', ROOT/'src/htp_reproduction/stage2_rqvae.py',
        ROOT/'src/htp_reproduction/stage234_pilot10.py', ROOT/'src/htp_reproduction/h1_sources.py',
        ROOT/'src/htp_reproduction/common.py', ROOT/'src/htp_reproduction/gpu_guard.py',
        ROOT/'src/htp_reproduction/stage2_gpu_check.py', ROOT/'src/htp_reproduction/stage2_native_data.py', ROOT/'src/htp_reproduction/stage2_segments.py',
        ROOT/'src/htp_reproduction/stage2_vector_check.py', ROOT/'uv.lock', UPSTREAM/'utils.py',
        UPSTREAM/'model/rqvae.py', UPSTREAM/'model/rq_quant.py', UPSTREAM/'model/unet.py']
    r = dict(experiment_id=args.output.name, status='running', kind='stage2_pilot10_tokenizer_training', experiment_scope='pilot10',
        data_fraction=.1, test_dispatch_allowed=False, full_dispatch_allowed=False,
        formal_hypothesis_result=False, city=args.city, variant=args.variant, seed=42, epochs=100,
        logical_rank_batch=512, logical_ranks_per_update=4, effective_batch=2048,
        tail_policy='all selected 10% TRAIN trips exactly once/epoch; no DDP tail duplication',
        loss_reduction='within each logical rank: point-mean reconstruction and block-mean RQ; equal mean over up to4 ranks',
        precision='BF16 autocast, FP32 parameters', git_revision=rev,
        upstream_revision='66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75', output=str(args.output),
        started_utc=datetime.now(timezone.utc).isoformat(), gpu=args.gpu,
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        source_code_sha256={str(x.relative_to(ROOT)):sha256(x) for x in paths},
        resume_status='full epoch-boundary state preserved; resume execution not implemented/tested',
        evaluation='pilot10 training only; own 10% VAL reconstruction/tasks and LLM generation pending; no full-data result')
    dump_json(args.output / 'run.json', r)
    try:
        with claim_gpus([args.gpu]): execute(args, r)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['elapsed_seconds'] = time.monotonic() - start
        r['gpu_hours'] = r.get('gpu_seconds', 0.) / 3600
        dump_json(args.output / 'run.json', r)


if __name__ == '__main__': main()
