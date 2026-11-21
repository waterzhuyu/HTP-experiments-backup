"""Fit matched single-codebook VQ or FSQ on the exact Stage2 pilot10 TRAIN."""
import argparse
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
from torch.utils.data import DataLoader

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_train import (MicrobatchPolicy, TrainingCollator, atomic_torch_save, audit_single_trip_capacity,
                                   construct_model, get_optimizer, get_scheduler, geometry_bank, weighted_micro_loss,
                                   worker_init)
from .stage3_e5_pilot10_training import code_paths
from .stage3_equant_quantizer import make_single_quantizer


METHODS = ('vq512', 'fsq512')
VARIANTS = ('E3-a', 'E3-b', 'E3-c')
EPOCHS = 100
RANK_BATCH = 512
RANKS = 4
CODE_COUNT = 512
SAVE_EPOCHS = (1, 25, 50, 75, 100)


def models(config, embedding, variant, method):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    base, model = construct_model(config, embedding, variant)
    if method is not None:
        dim = base.rq_pre_quant_linear.out_features
        base.rq_quant = make_single_quantizer(method, dim)
        if base.rq_quant.n_embed != [CODE_COUNT]:
            raise ValueError('Both single-codebook arms must have exactly 512 possible IDs')
    return base, model


def code_histogram(output, device):
    code = output['codes'] if 'codes' in output else output['code']
    if code.shape[-1] != 1 or code.dtype != torch.long:
        raise ValueError('One integer ID per live trajectory support required')
    # The original stride decoder uses -1 for a padded position.
    code = code.reshape(-1)
    code = code[code >= 0]
    hits = torch.zeros(CODE_COUNT, dtype=torch.long, device=device)
    hits.scatter_add_(0, code, torch.ones_like(code))
    return hits, len(code)


def train_rank(model, group, rank_denominator, device, hits, *, amp):
    local = 0.
    for micro in group['microbatches']:
        batch = {k: v.to(device, non_blocking=device.type == 'cuda') for k, v in micro['inputs'].items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(**batch)
            loss = weighted_micro_loss(out, micro['points'], micro['blocks'],
                                       group['total_points'], group['total_blocks'], rank_denominator)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite quantizer training loss')
        loss.backward()
        local += float(loss.detach())
        with torch.no_grad():
            seen, count = code_histogram(out, device)
            if count != micro['blocks']:
                raise ValueError('Quantizer code count differs from the frozen nonempty block supports')
            hits.add_(seen)
    return local


def code_statistics(counts):
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (CODE_COUNT,) or np.any(counts < 0) or not counts.sum():
        raise ValueError('Expected full single-codebook histogram with observed uses')
    nonzero = counts[counts > 0]
    probabilities = nonzero / counts.sum()
    bits = float(-(probabilities * np.log2(probabilities)).sum())
    return dict(observed_codes=int(counts.sum()), used_codes=len(nonzero), max_share=float(probabilities.max()),
                entropy_bits=bits, perplexity=2. ** bits, nominal_bits_per_support=9, histogram=counts.tolist())


def fit(args, result):
    dataset = PilotNativeDataset(args.city, args.manifest, 'train')
    source = dataset.source
    cfg = source['cfg']
    if cfg['batch_size'] != RANK_BATCH or cfg['optimizer']['n_epochs'] != EPOCHS:
        raise ValueError('Must use the same original optimizer and update budget as Stage2 RQ')
    geometry, lengths = geometry_bank(source)
    policy = MicrobatchPolicy()
    result['capacity_preflight'] = audit_single_trip_capacity(dataset, args.variant, policy)
    collate = TrainingCollator(args.variant, cfg['mbr'], source['prepared']['normalization'],
                               geometry, lengths, policy)
    emb = source['data'] / 'road_emb_128d.pt'
    embedding = torch.load(emb, map_location='cpu', weights_only=True)
    base, model = models(cfg, embedding, args.variant, args.quantizer)
    initial = base.encoder.conv_in.weight.detach().numpy().tobytes()
    rank_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=RANK_BATCH, shuffle=True, generator=rank_rng,
                        num_workers=2, persistent_workers=True, prefetch_factor=2, pin_memory=True,
                        collate_fn=collate, worker_init_fn=worker_init, drop_last=False)
    total_ranks = len(loader)
    updates_per_epoch = math.ceil(total_ranks / RANKS)
    result.update(input_rows=len(dataset), updates_per_epoch=updates_per_epoch, optimizer_steps=0,
                  initial_shared_encoder_sha256=hashlib.sha256(initial).hexdigest(), expected_epochs=EPOCHS,
                  manifest=str(dataset.manifest), manifest_sha256=sha256(dataset.manifest / 'run.json'),
                  normalization=source['prepared']['normalization'], resolved_model_config=cfg,
                  source_sha256=source['evidence'].hashes, road_embedding_sha256=sha256(emb),
                  code_width=1, vocabulary_size=CODE_COUNT, latent_dimension=base.rq_pre_quant_linear.out_features,
                  rq_reference_sizes=[cfg['RQ_quant']['base_vocab_size'] // x for x in cfg['RQ_quant']['vocab_multi']],
                  model_parameters=sum(p.numel() for p in base.parameters()), microbatch_policy=vars(policy),
                  planned_optimizer_steps=EPOCHS * updates_per_epoch, checkpoint_epochs=list(SAVE_EPOCHS))
    with claim_gpus([args.gpu]):
        result['launch_idle_recheck'] = idle_unreserved(args.gpu)
        start = time.monotonic()
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        try:
            model.train().to(device)
            optimizer = get_optimizer(model.parameters(), cfg['optimizer'])
            scheduler = get_scheduler(optimizer, cfg['optimizer'])
            torch.cuda.manual_seed_all(42)
            torch.cuda.reset_peak_memory_stats(device)
            step = 0
            result.update(optimizer=dict(name=type(optimizer).__name__, defaults=optimizer.defaults),
                          actual_device=torch.cuda.get_device_name(device))
            journal = args.output / 'epochs.jsonl'
            with journal.open('x') as log:
                for epoch in range(EPOCHS):
                    record_start = time.monotonic()
                    rank_rng.manual_seed(42 + epoch)
                    scheduler.step(epoch)
                    seen = np.zeros(len(dataset.raw_ids), dtype=bool)
                    hist = torch.zeros(CODE_COUNT, dtype=torch.long, device=device)
                    block_total = 0
                    total_loss = 0.
                    optimizer.zero_grad(set_to_none=True)
                    for index, group in enumerate(loader):
                        ids = np.asarray(group['raw_rows'], dtype=np.int64)
                        if len(np.unique(ids)) != len(ids) or seen[ids].any():
                            raise ValueError('Duplicate physical TRAIN trip or repeated update')
                        seen[ids] = True
                        denom = min(RANKS, total_ranks - (index // RANKS) * RANKS)
                        total_loss += train_rank(model, group, denom, device, hist, amp=True)
                        block_total += group['total_blocks']
                        if index % RANKS == RANKS - 1 or index + 1 == total_ranks:
                            norm = torch.linalg.vector_norm(torch.stack(
                                [p.grad.norm() for p in model.parameters() if p.grad is not None]))
                            if not torch.isfinite(norm):
                                raise FloatingPointError('Nonfinite quantizer training gradient')
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            step += 1
                            if step <= 3 or step % 5 == 0:
                                result.update(optimizer_steps=step, active_epoch=epoch + 1, ranks_finished=index + 1)
                                dump_json(args.output / 'run.json', result)
                    if int(seen.sum()) != len(dataset) or not seen[dataset.indices].all():
                        raise ValueError('Every canonical selected TRAIN trip must occur once each epoch')
                    stats = code_statistics(hist.cpu().numpy())
                    if stats['observed_codes'] != block_total or step != (epoch + 1) * updates_per_epoch:
                        raise ValueError('Epoch quantizer support or optimizer budget differs')
                    item = dict(epoch=epoch + 1, optimizer_steps=step, train_rows=int(seen.sum()),
                                seconds=time.monotonic() - record_start, mean_update_loss=total_loss / updates_per_epoch,
                                learning_rate=optimizer.param_groups[0]['lr'], codebook=stats)
                    base.rq_quant.reset_codebook_hit()
                    if item['epoch'] in SAVE_EPOCHS:
                        checkpoint = args.output / 'checkpoints' / f'epoch_{item["epoch"]:03d}' / 'training.pt'
                        checkpoint.parent.mkdir(parents=True, exist_ok=False)
                        atomic_torch_save(dict(model=base.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), epoch=item['epoch'], optimizer_steps=step,
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                            python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                            loader_rng=rank_rng.get_state()), checkpoint)
                        result.setdefault('checkpoints', []).append(dict(
                            epoch=item['epoch'], path=str(checkpoint), sha256=sha256(checkpoint)))
                    log.write(json.dumps(item, allow_nan=False) + '\n')
                    log.flush()
                    result.update(optimizer_steps=step, completed_epochs=epoch + 1, last_epoch=item)
                    dump_json(args.output / 'run.json', result)
                    print(json.dumps({k: v for k, v in item.items() if k != 'codebook'}), flush=True)
            final = args.output / 'model.pt'
            atomic_torch_save(base.state_dict(), final)
            result.update(model_sha256=sha256(final), epochs_sha256=sha256(journal),
                          peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device))
        finally:
            result['gpu_hours'] = (time.monotonic() - start) / 3600.
    source['evidence'].recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--quantizer', choices=METHODS, required=True)
    p.add_argument('--gpu', type=int, required=True)
    for field in ('manifest', 'output'):
        p.add_argument('--' + field, type=Path, required=True)
    args = p.parse_args()
    if args.gpu < 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        p.error('Select one idle physical GPU explicitly with CUDA_VISIBLE_DEVICES')
    args.manifest, args.output = owned(args.manifest), owned(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(kind='stage3_equant_pilot10_training', city=args.city, variant=args.variant,
                  quantizer=args.quantizer, seed=42, gpu=args.gpu, gpu_hours=0., status='running',
                  population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False,
                  source_code_sha256={n: sha256(ROOT / n) for n in code_paths(__file__)},
                  git_revision=revision(), started_utc=datetime.now(timezone.utc).isoformat(),
                  precision='BF16 CUDA autocast; FP32 parameters',
                  loss='Mean across up to four logical ranks; point-weighted percent MSE+dXY MSE plus block-weighted quantizer loss',
                  quantizer_loss='Mean VQ error plus 0.25 commitment' if args.quantizer == 'vq512' else 'No VQ or commitment loss',
                  training_initialization='Identical seed42 upstream model construction and road embeddings before quantizer replacement',
                  rank_batch=RANK_BATCH, ranks_per_update=RANKS, effective_trips_per_update=RANK_BATCH * RANKS,
                  tail_policy='Each fixed TRAIN trip once per epoch incl. incomplete rank and update',
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(args.output / 'run.json', result)
    try:
        idle_unreserved(args.gpu)
        torch.set_num_threads(2)
        fit(args, result)
        if any(sha256(ROOT / n) != h for n, h in result['source_code_sha256'].items()):
            raise ValueError('E-quant trainer source changed during the run')
        result['status'] = 'completed'
    except BaseException:
        result.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output / 'run.json', result)


if __name__ == '__main__':
    main()
