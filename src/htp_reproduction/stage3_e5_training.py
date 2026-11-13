"""E5 full-population training engine, isolated from live Stage2 source pins.

This is a worker component, not a launcher or a research-gate decision. There is
no CLI/queue entry point. The future E5 launcher must authenticate the Stage2
selection and freeze paired rate-distortion/acceptance criteria before calling
fit_full_e5. No partial-dataset, fewer-epoch or warm-start mode is exposed.
"""
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, UPSTREAM, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .h1_sources import CITY_COUNTS
from .stage2_gpu_check import idle
from .stage2_native_data import NativeStage2Dataset, collate_native
from .stage2_rqvae import Stage2BlockRQVAE
from .stage2_segments import road_blocks
from .stage2_train import (MicrobatchPolicy, micro_groups, weighted_micro_loss,
    worker_init, atomic_torch_save, RQVAE, get_optimizer, get_scheduler)
from .stage2_vector_check import geometry_bank
from .stage3_e5 import E5Rule, rule_road_blocks, collate_e5_native


def row_layout(row, rule):
    r = row['record']
    if rule is None:
        return road_blocks(r['path'], row['occurrence'], r['time_seq'], variant='E3-c')
    if not isinstance(rule, E5Rule):
        raise ValueError('An E5Rule or explicit road-only None is required')
    return rule_road_blocks(r['path'], row['occurrence'], r['time_seq'],
                           r['gps_seq'], rule=rule)['blocks']


class E5TrainingCollator:
    """Exact per-rank point/block denominators, independent of microbatch size."""
    def __init__(self, rule, mbr, normalization, bank, bank_lengths, policy, *, view):
        if view != 'full_native':
            raise ValueError('Training engine requires complete native trips')
        if rule is not None and not isinstance(rule, E5Rule):
            raise ValueError('Explicit rule or road-only baseline required')
        self.rule, self.mbr, self.normalization = rule, mbr, normalization
        self.bank, self.bank_lengths, self.policy = bank, bank_lengths, policy

    def __call__(self, rows):
        if not rows:
            raise ValueError('Empty logical rank')
        stats, point_counts = [], []
        raw = [int(row['raw_row']) for row in rows]
        if len(set(raw)) != len(raw) or min(raw) < 0:
            raise ValueError('Repeated or invalid raw row in rank')
        for row in rows:
            counts = [b.count for b in row_layout(row, self.rule) if b.count]
            stats.append((len(counts), max(counts), len(row['record']['path'])))
            point_counts.append(sum(counts))
        batches = []
        for ids in micro_groups(stats, self.policy):
            selected = [rows[i] for i in ids]
            kwargs = dict(mbr=self.mbr, z_score=self.normalization,
                          road_geo=self.bank, road_geo_lens=self.bank_lengths)
            batch = (collate_native(selected, variant='E3-c', **kwargs) if self.rule is None
                     else collate_e5_native(selected, rule=self.rule, **kwargs))
            batches.append(dict(inputs=batch['model_inputs'],
                points=sum(point_counts[i] for i in ids),
                blocks=sum(stats[i][0] for i in ids), trips=len(ids)))
        return dict(microbatches=batches, total_points=sum(point_counts),
            total_blocks=sum(s[0] for s in stats), raw_rows=raw)


def capacity_audit(dataset, rule, policy):
    """Every frozen TRAIN trip must fit alone; never drop an oversized trip."""
    maxima = np.zeros(4, dtype=np.int64)
    for row in dataset:
        counts = [b.count for b in row_layout(row, rule) if b.count]
        blocks, width, roads = len(counts), max(counts), len(row['record']['path'])
        if not policy.fits([(blocks, width, roads)]):
            raise ValueError('One full TRAIN trip exceeds memory policy: ' + str(row['raw_row']))
        maxima = np.maximum(maxima, [blocks*width, blocks*width*roads,
                                    blocks*width*width, roads*roads])
    return dict(rows=len(dataset), all_trips_fit_individually=True,
        maximum_single_trip_costs=dict(zip(
            ['padded_points','cross_pairs','self_pairs','road_pairs'], maxima.tolist())))


def _population(expected_raw_rows):
    ids = np.asarray(expected_raw_rows)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids)
            or (ids < 0).any() or len(np.unique(ids)) != len(ids)):
        raise ValueError('Unique nonnegative complete population indices required')
    return set(map(int, ids))


def train_epoch(model, optimizer, loader, expected_raw_rows, *, device, step=0,
                on_update=None):
    """One exact-population epoch, four logical ranks/update and real tail.

    CPU FP32 supports engineering tests only; production fit_full_e5 requires
    CUDA BF16 autocast + FP32 parameters. Dropout remains the original model's.
    The tail averages only the actually present ranks; no extra /4 is applied.
    """
    expected = _population(expected_raw_rows)
    seen, updates = set(), []
    total_ranks = len(loader)
    if total_ranks < 1:
        raise ValueError('No rank batches')
    device = torch.device(device)
    if device.type not in {'cpu', 'cuda'}:
        raise ValueError('Unsupported training device')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = dict(loss=0., recon_loss=0., quant_loss=0., points=0, blocks=0, trips=0)
    micro_count = processed_ranks = 0
    for rank_index, group in enumerate(loader):
        if rank_index >= total_ranks:
            raise ValueError('Loader yielded more logical ranks than declared')
        raw = list(map(int, group['raw_rows']))
        if not raw or len(set(raw)) != len(raw) or set(raw) & seen or not set(raw) <= expected:
            raise ValueError('Unknown, repeated or empty TRAIN rank')
        micros = group['microbatches']
        if (not micros or sum(m['trips'] for m in micros) != len(raw)
                or sum(m['points'] for m in micros) != group['total_points']
                or sum(m['blocks'] for m in micros) != group['total_blocks']):
            raise ValueError('Microbatch denominators do not conserve the logical rank')
        seen.update(raw)
        virtual_ranks = min(4, total_ranks - (rank_index // 4) * 4)
        for micro in micros:
            batch = {k:v.to(device, non_blocking=device.type == 'cuda')
                     for k,v in micro['inputs'].items()}
            # Reject wrong bookkeeping before applying loss weights.
            if (len(batch['lengths']) != micro['trips']
                    or int(batch['lengths'].sum()) != micro['points']):
                raise ValueError('Microbatch input lengths differ from declared point support')
            context = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
            with context:
                out = model(**batch)
                if (int(out['point_mask'].sum()) != micro['points']
                        or len(out['codes']) != micro['blocks']):
                    raise ValueError('Actual model point/block support differs from loss denominators')
                loss = weighted_micro_loss(out, micro['points'], micro['blocks'],
                    group['total_points'], group['total_blocks'], virtual_ranks)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite E5 training loss')
            loss.backward()
            accumulation['loss'] += float(loss.detach())
            accumulation['recon_loss'] += float(out['recon_loss'].detach()) * micro['points'] / group['total_points'] / virtual_ranks
            accumulation['quant_loss'] += float(out['quant_loss'].detach()) * micro['blocks'] / group['total_blocks'] / virtual_ranks
            for key in ('points', 'blocks', 'trips'):
                accumulation[key] += micro[key]
            micro_count += 1
            del out, loss, batch
        processed_ranks += 1
        if rank_index % 4 == 3 or rank_index == total_ranks - 1:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads:
                raise ValueError('No trainable gradients')
            norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite E5 training gradient')
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            progress = dict(optimizer_steps=step, rank_batches_processed=processed_ranks,
                rank_batches_in_epoch=total_ranks, unique_trips_in_epoch=len(seen),
                microbatches_in_epoch=micro_count, gradient_norm=float(norm),
                lr=optimizer.param_groups[0]['lr'], **accumulation)
            updates.append(progress)
            if on_update is not None:
                on_update(progress)
            accumulation = dict(loss=0., recon_loss=0., quant_loss=0., points=0, blocks=0, trips=0)
    if processed_ranks != total_ranks or seen != expected:
        raise ValueError('Epoch did not cover the exact complete frozen TRAIN population')
    return dict(optimizer_steps=step, exact_unique_trips=len(seen),
        microbatches=micro_count, updates=updates,
        **{k:float(np.mean([u[k] for u in updates])) for k in ('loss','recon_loss','quant_loss')})


def production_dataset(city):
    if city not in CITY_COUNTS:
        raise ValueError('Unsupported frozen city')
    root = ROOT / 'artifacts/stage2_native' / f'{city}_20261114_attempt1'
    dataset = NativeStage2Dataset(root, 'train', view='full_native', ambiguity_policy='earliest')
    source = dataset.source
    if source['city'] != city or len(dataset) != CITY_COUNTS[city]['train']:
        raise ValueError('Complete frozen city TRAIN required')
    # Add native alignment files themselves to terminal evidence; the upstream
    # adapter authenticates them on read but does not retain them in its map.
    manifest = source['evidence'].record(root / 'run.json')
    for name, digest in manifest['output_sha256'].items():
        source['evidence'].check(root / name, digest)
    cfg = source['cfg']
    if cfg['batch_size'] != 512 or cfg['optimizer']['n_epochs'] != 100:
        raise ValueError('Original logical batch and full epoch budget required')
    source['evidence'].recheck()
    return dataset


def _code_paths():
    names = ['stage3_e5_training', 'stage3_e5', 'stage2_train', 'stage2_segments',
             'stage2_native_data', 'stage2_encoder', 'stage2_rqvae',
             'stage2_vector_check', 'h1_sources', 'common', 'gpu_guard', 'stage2_gpu_check']
    return [*(ROOT/'src/htp_reproduction'/f'{n}.py' for n in names), ROOT/'uv.lock',
            *(UPSTREAM/p for p in ['utils.py','model/rqvae.py','model/rq_quant.py','model/unet.py'])]


def fit_full_e5(*, city, rule, gpu, output, paired_protocol_path):
    """Internal full-TRAIN worker; launcher/release integration is still pending.

    paired_protocol_path is preserved as provenance, NOT interpreted as proof
    of Stage2 selection or research-gate approval. No automatic launcher calls
    this function. If Stage2 winner is not E3-c, architecture adaptation/review
    is needed before use; this component holds the E3-c architecture fixed.
    """
    if rule is not None and not isinstance(rule, E5Rule):
        raise ValueError('Explicit rule or road-only baseline required')
    if type(gpu) is not int or gpu < 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Explicit single physical GPU visibility required')
    protocol = Path(paired_protocol_path).resolve()
    if not protocol.is_file() or not protocol.read_text().strip():
        raise ValueError('Concrete paired experiment protocol required before production use')
    rev, start = revision(), time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = dict(experiment_id=output.name, kind='stage3_e5_full_tokenizer_training',
        status='running', city=city, seed=42, epochs=100, architecture='E3-c',
        rule=asdict(rule) if rule is not None else None,
        git_revision=rev, output=str(output), gpu=gpu,
        started_utc=datetime.now(timezone.utc).isoformat(),
        paired_protocol=str(protocol), paired_protocol_sha256=sha256(protocol),
        logical_rank_batch=512, logical_ranks_per_update=4, effective_batch=2048,
        precision='BF16 autocast, FP32 parameters', formal_hypothesis_result=False,
        initialization='Original RQVAE constructor seed42 and original Node2Vec; no warm start',
        source_code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in _code_paths()},
        invocation=dict(function='htp_reproduction.stage3_e5_training.fit_full_e5',
            city=city, rule=asdict(rule) if rule is not None else None, gpu=gpu,
            output=str(output), paired_protocol_path=str(protocol)),
        resume_status='epoch state retained; no resume execution implemented',
        evaluation='Training only; no reconstruction/LLM/quality or fair-budget gate decision')
    dump_json(output/'run.json', record)
    try:
        with claim_gpus([gpu]):
            record['initial_idle'] = idle(gpu)
            dataset = production_dataset(city)
            source, policy = dataset.source, MicrobatchPolicy()
            evidence, cfg = source['evidence'], source['cfg']
            bank, bank_lengths = geometry_bank(source)
            record['capacity_preflight'] = capacity_audit(dataset, rule, policy)
            evidence.check(protocol, record['paired_protocol_sha256'])
            for name, digest in record['source_code_sha256'].items():
                evidence.check(ROOT/name, digest)
            road_file = source['data']/'road_emb_128d.pt'
            evidence.check(road_file, source['prepared']['source_sha256'][road_file.name])
            emb = torch.load(road_file, map_location='cpu', weights_only=True)
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            base = RQVAE(cfg, emb)
            initial_encoder = base.encoder.conv_in.weight.detach().clone()
            initial_book = base.rq_quant.codebooks[0].codebook.weight.detach().clone()
            record.update(training_dataset_rows=len(dataset), full_train_population_verified=len(dataset),
                data_source_sha256=evidence.hashes.copy(), resolved_model_config=cfg,
                train_normalization=source['prepared']['normalization'], microbatch_policy=asdict(policy),
                initial_encoder_sha256=hashlib.sha256(initial_encoder.numpy().tobytes()).hexdigest(),
                initial_codebook_sha256=hashlib.sha256(initial_book.numpy().tobytes()).hexdigest(),
                model_parameters=sum(p.numel() for p in base.parameters()),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark)
            record['launch_idle_recheck'] = idle(gpu)
            torch.cuda.manual_seed_all(42)
            model = Stage2BlockRQVAE(base).train().cuda()
            optimizer = get_optimizer(model.parameters(), cfg['optimizer'])
            scheduler = get_scheduler(optimizer, cfg['optimizer'])
            record['optimizer'] = dict(type=type(optimizer).__name__, defaults=optimizer.defaults,
                schedule=cfg['optimizer'], gradient_clipping=None)
            shuffle = torch.Generator()
            collator = E5TrainingCollator(rule, cfg['mbr'], source['prepared']['normalization'],
                bank, bank_lengths, policy, view='full_native')
            loader = DataLoader(dataset, batch_size=512, shuffle=True, generator=shuffle,
                num_workers=2, persistent_workers=True, prefetch_factor=2, pin_memory=True,
                collate_fn=collator, worker_init_fn=worker_init, drop_last=False)
            record['expected_optimizer_steps'] = 100*math.ceil(len(loader)/4)
            gpu_started, step = time.monotonic(), 0
            torch.cuda.reset_peak_memory_stats()
            dump_json(output/'run.json', record)
            for epoch in range(100):
                shuffle.manual_seed(42+epoch)
                scheduler.step(epoch)
                begin = time.monotonic()
                def update(progress):
                    if progress['optimizer_steps'] <= 3 or progress['optimizer_steps'] % 5 == 0:
                        record.update(optimizer_steps=progress['optimizer_steps'],
                            progress=dict(epoch=epoch+1, **progress),
                            gpu_seconds=time.monotonic()-gpu_started,
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                        dump_json(output/'run.json', record)
                        print(json.dumps(record['progress']), flush=True)
                result = train_epoch(model, optimizer, loader, dataset.indices,
                                     device='cuda', step=step, on_update=update)
                step = result.pop('optimizer_steps')
                result.pop('updates')
                torch.cuda.synchronize()
                hits = [b.codebook_hit.detach().cpu().tolist() for b in base.rq_quant.codebooks]
                base.reset_codebook_hit()
                report = dict(epoch=epoch+1, optimizer_steps=step,
                    epoch_seconds=time.monotonic()-begin, lr=optimizer.param_groups[0]['lr'], **result)
                ckpt = output/'checkpoints'/f'epoch_{epoch+1:03d}'
                ckpt.mkdir(parents=True, exist_ok=False)
                atomic_torch_save(dict(model=base.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(), python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(), shuffle_rng=shuffle.get_state(),
                    next_epoch=epoch+1, optimizer_steps=step, rule=record['rule'],
                    source_code_sha256=record['source_code_sha256'],
                    data_source_sha256=record['data_source_sha256']), ckpt/'training.pt')
                dump_json(ckpt/'complete.json', dict(**report,
                    checkpoint_sha256=sha256(ckpt/'training.pt'), codebook_hits=hits))
                with (output/'epochs.jsonl').open('a') as f:
                    f.write(json.dumps(report)+'\n')
                record.update(completed_epochs=epoch+1, optimizer_steps=step, last_epoch=report,
                    latest_checkpoint=str(ckpt), gpu_seconds=time.monotonic()-gpu_started,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                dump_json(output/'run.json', record)
            if step != record['expected_optimizer_steps']:
                raise ValueError('Completed optimizer budget differs')
            atomic_torch_save(base.state_dict(), output/'model.pt')
            evidence.recheck()
            record.update(status='completed', checkpoint_sha256=sha256(output/'model.pt'),
                encoder_max_update=float((base.encoder.conv_in.weight.detach().cpu()-initial_encoder).abs().max()),
                first_codebook_max_update=float((base.rq_quant.codebooks[0].codebook.weight.detach().cpu()-initial_book).abs().max()))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(elapsed_seconds=time.monotonic()-start,
            gpu_hours=record.get('gpu_seconds', 0.)/3600,
            finished_utc=datetime.now(timezone.utc).isoformat())
        dump_json(output/'run.json', record)
    return record

