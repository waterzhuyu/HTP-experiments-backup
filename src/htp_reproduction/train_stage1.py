"""Run the untouched upstream Trainer with auditable epoch checkpoints."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from .common import ROOT, UPSTREAM, dump_json, load_upstream, revision, sha256

load_upstream()
from dataloader_stage1 import get_dataloader
from model.rqvae import RQVAE
from stage1_trainer import Trainer


class RecordedTrainer(Trainer):
    """Keep upstream train_step/train_epoch; add metrics and recovery only."""

    def train_step(self, batch_data):
        result = super().train_step(batch_data)
        if not np.isfinite(result[:5]).all():
            raise FloatingPointError('Nonfinite upstream loss')
        self.epoch_losses.append(result[:5])
        self.epoch_samples += len(batch_data['traj_id'])
        return result

    def run_epochs(self, record, out, resume=None):
        self.global_step = 0
        self.eval_global_step = 0
        start_epoch = 0
        # timm's scheduler is not a torch LRScheduler; explicitly register it.
        self.accelerator.register_for_checkpointing(self.scheduler)
        if resume:
            recovery = json.loads((Path(resume)/'complete.json').read_text())
            if recovery['source_sha256'] != record['source_sha256']:
                raise ValueError('Cannot resume after implementation/config/data changed')
            if recovery['controls'] != record['resume_controls']:
                raise ValueError('Cannot resume with different seed/world size/config')
            self.accelerator.load_state(str(resume))
            start_epoch = recovery['next_epoch']
            self.global_step = recovery['global_step']
        self.epoch_reports = []
        for epoch in range(start_epoch, self.n_epochs):
            self.epoch_losses = []
            self.epoch_samples = 0
            started = time.monotonic()
            # DataLoaderShard normally advances this each iteration; setting the
            # same epoch explicitly also makes epoch-boundary resume well-defined.
            self.train_loader.set_epoch(epoch)
            super().train_epoch(epoch)
            torch.cuda.synchronize()
            values = np.asarray(self.epoch_losses, dtype=np.float64)
            totals = torch.tensor([*values.sum(axis=0), len(values), self.epoch_samples],
                                  device=self.accelerator.device, dtype=torch.float64)
            totals = self.accelerator.reduce(totals, reduction='sum').cpu().tolist()
            report = dict(epoch=epoch+1, optimizer_steps=self.global_step,
                loss=totals[0]/totals[5], recon_loss=totals[1]/totals[5],
                quant_loss=totals[2]/totals[5], percent_loss=totals[3]/totals[5],
                dxy_loss=totals[4]/totals[5], samples_with_ddp_tail_padding=int(totals[6]),
                epoch_seconds=time.monotonic()-started,
                lr=self.optimizer.param_groups[0]['lr'])
            self.accelerator.unwrap_model(self.model).reset_codebook_hit()
            checkpoint = out/'recovery'/f'epoch_{epoch+1:03d}'
            self.accelerator.save_state(str(checkpoint), safe_serialization=True)
            self.accelerator.wait_for_everyone()
            if self.is_main_process:
                dump_json(checkpoint/'complete.json', dict(next_epoch=epoch+1,
                    global_step=self.global_step, source_sha256=record['source_sha256'],
                    controls=record['resume_controls']))
                with (out/'epochs.jsonl').open('a') as f:
                    f.write(json.dumps(report)+'\n')
                record.update(completed_epochs=epoch+1, optimizer_steps=self.global_step,
                              last_epoch=report, resume_checkpoint=str(checkpoint))
                dump_json(out/'run.json', record)
                print(json.dumps({'epoch_complete': report}), flush=True)
            self.epoch_reports.append(report)
        if self.is_main_process:
            self.writer.close()


def main(args):
    rev = revision()
    started = time.monotonic()
    accelerator = Accelerator(mixed_precision='bf16',
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    if accelerator.num_processes != args.expected_world_size:
        raise RuntimeError('Unexpected world size; refusing to silently alter batch budget')
    set_seed(args.seed)
    # Official stage1_main uses accelerate.set_seed, not utils.set_seed: do not
    # silently enable extra deterministic algorithms not present in upstream.
    out = ROOT/'artifacts/runs'/args.city/args.exp_name
    if accelerator.is_main_process:
        if out.exists() and not args.resume:
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=bool(args.resume))
        (out/'rqvae').mkdir(exist_ok=True)
    accelerator.wait_for_everyone()
    record = dict(experiment_id=args.exp_name, status='running', city=args.city,
        git_revision=rev, upstream_revision='66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75',
        started_utc=datetime.now(timezone.utc).isoformat(), seed=args.seed,
        command=' '.join(sys.argv), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        world_size=accelerator.num_processes, smoke_steps=args.smoke_steps,
        scope='engineering smoke' if args.smoke_steps else 'full Notion stage0 RQ-VAE',
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        precision='bf16 autocast, FP32 parameters', output=str(out),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark)
    if args.resume:
        previous = json.loads((out/'run.json').read_text())
        record['git_revision'] = previous['git_revision']
        record['resume_history'] = previous.get('resume_history', []) + [
            dict(revision=rev, checkpoint=args.resume, previous_elapsed_seconds=previous.get('elapsed_seconds'),
                 started_utc=record['started_utc'])]
    if accelerator.is_main_process:
        dump_json(out/'run.json', record)
    try:
        config = yaml.safe_load((UPSTREAM/f'config/{args.city}/stage1_config.yaml').read_text())
        config['data_dir'] = str(Path(args.data_dir).resolve())
        config['save_dir'] = str(ROOT/'artifacts/runs'/args.city)
        if args.smoke_steps:
            config['optimizer']['n_epochs'] = 1
        data = Path(config['data_dir'])/args.city
        prepared = json.loads((data/'run.json').read_text())
        if prepared['status'] != 'completed':
            raise RuntimeError('Full data preparation has not completed')
        record['data_preparation'] = prepared
        record['resolved_config'] = config
        record['per_rank_batch'] = config['batch_size']
        record['effective_batch'] = config['batch_size']*accelerator.num_processes
        record['resume_controls'] = dict(config=config.copy(), seed=args.seed,
            world_size=accelerator.num_processes, smoke_steps=args.smoke_steps)
        paths = [UPSTREAM/'model/rqvae.py', UPSTREAM/'model/unet.py', UPSTREAM/'model/rq_quant.py',
            UPSTREAM/'dataloader_stage1.py', UPSTREAM/'stage1_trainer.py', UPSTREAM/'utils.py',
            ROOT/'src/htp_reproduction/train_stage1.py', ROOT/'uv.lock']
        record['source_sha256'] = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
        record['source_sha256'].update({str(data/n): h for n,h in prepared['output_sha256'].items()})
        road_emb = torch.load(data/'road_emb_128d.pt', weights_only=True)
        loader = get_dataloader(config['data_dir'], args.city, config['batch_size'], config['mbr'])
        if args.smoke_steps:
            count = min(len(loader.dataset), config['batch_size']*accelerator.num_processes*args.smoke_steps)
            loader = DataLoader(Subset(loader.dataset, range(count)), batch_size=config['batch_size'],
                shuffle=True, collate_fn=loader.collate_fn)
        record['training_dataset_rows'] = len(loader.dataset)
        model = RQVAE(config=config, road_emb=road_emb)
        initial_encoder = model.encoder.conv_in.weight.detach().cpu().clone()
        initial_codebook = model.rq_quant.codebooks[0].codebook.weight.detach().cpu().clone()
        record['model_parameters'] = sum(p.numel() for p in model.parameters())
        config['num_roads'] = road_emb.shape[0]
        config['args_settings'] = dict(seed=args.seed, city=args.city, exp_name=args.exp_name)
        if accelerator.is_main_process:
            (out/'stage1_config.yaml').write_text(yaml.safe_dump(config))
            dump_json(out/'run.json', record)
        trainer = RecordedTrainer(args=SimpleNamespace(**vars(args)), config=config, model=model,
            train_loader=loader, log_dir=out, model_dir=out/'rqvae', accelerator=accelerator)
        torch.cuda.reset_peak_memory_stats()
        train_started = time.monotonic()
        trainer.run_epochs(record, out, args.resume)
        torch.cuda.synchronize()
        record['training_seconds'] = time.monotonic()-train_started
        memory = torch.tensor([torch.cuda.max_memory_allocated()/2**20], device=accelerator.device)
        record['peak_memory_mib_per_rank'] = accelerator.gather(memory).cpu().tolist()
        record['optimizer_steps'] = trainer.global_step
        trained = accelerator.unwrap_model(trainer.model)
        record['encoder_max_update_from_seeded_init'] = float((trained.encoder.conv_in.weight.detach().cpu()-initial_encoder).abs().max())
        record['first_codebook_max_update_from_seeded_init'] = float((trained.rq_quant.codebooks[0].codebook.weight.detach().cpu()-initial_codebook).abs().max())
        record['completed_epochs'] = config['optimizer']['n_epochs']
        record['status'] = 'completed'
        record['checkpoint_sha256'] = sha256(out/'rqvae/rqvae.pt')
    except BaseException:
        record['status'] = 'failed'
        record['error'] = traceback.format_exc()
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic()-started
        record['gpu_hours'] = record['elapsed_seconds']*accelerator.num_processes/3600
        if accelerator.is_main_process:
            dump_json(out/'run.json', record)
    accelerator.end_training()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--city', choices=['chengdu','porto'], required=True)
    p.add_argument('--exp-name', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data-dir', default='artifacts/data_v2')
    p.add_argument('--expected-world-size', type=int, default=4)
    p.add_argument('--smoke-steps', type=int, default=0)
    p.add_argument('--resume')
    main(p.parse_args())
