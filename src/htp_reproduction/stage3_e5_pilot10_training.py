"""Own selected10% E5 training; standalone worker, no automatic dispatch/resume."""
import argparse
import ast
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, UPSTREAM, dump_json, revision, sha256
from .gpu_guard import claim_gpus
from .h1_sources import CITY_COUNTS
from .stage234_pilot10 import POLICY
from .stage2_gpu_check import idle
from .stage2_pilot10_train import construct_model
from .stage2_train import MicrobatchPolicy, worker_init, atomic_torch_save, get_optimizer, get_scheduler
from .stage2_vector_check import geometry_bank
from .stage3_e5_training import E5TrainingCollator, capacity_audit, train_epoch
from . import stage3_e5_pilot10_cost as cost

CONFIG = 'configs/stage3_e5_pilot10_training.json'
KIND = 'stage3_e5_pilot10_tokenizer_training'
INITIALIZATION = 'Original RQVAE constructor seed42; original Node2Vec road embeddings; no RQ warm start'
LAYOUTS = ('road_only', *cost.VARIANTS[2:])


def code_paths(entry=None):
    todo = [Path(__file__).resolve() if entry is None else Path(entry).resolve()]
    found = set()
    while todo:
        path = todo.pop()
        if path in found: continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for name in [node.module] if node.module else [a.name for a in node.names]:
                    dependency = ROOT/'src/htp_reproduction'/(name.replace('.', '/')+'.py')
                    if not dependency.is_file(): raise ValueError('Unresolved source dependency: '+name)
                    todo.append(dependency)
    found.update(UPSTREAM/p for p in ('utils.py','model/rqvae.py','model/rq_quant.py','model/unet.py'))
    found.update(ROOT/p for p in (CONFIG,cost.CONFIG,'configs/stage3_e5_rules.json','pyproject.toml','uv.lock'))
    return sorted(str(p.relative_to(ROOT)) for p in found)


def verify_code(record, evidence, paths=None):
    paths = code_paths() if paths is None else paths
    if set(record['source_code_sha256']) != set(paths):
        raise ValueError('Complete source inventory required')
    for name in paths:
        digest = record['source_code_sha256'][name]
        evidence.check(ROOT/name,digest)
        content = subprocess.check_output(['git','show',record['git_revision']+':'+name],cwd=ROOT)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError('Source bytes differ from producer Git: '+name)


def protocol():
    cfg = json.loads((ROOT/CONFIG).read_text())
    expected = dict(policy=POLICY,seed=42,data_fraction=.1,architecture='E3-c',
        epochs=100,logical_rank_batch=512,logical_ranks_per_update=4,effective_batch=2048,
        layouts=list(LAYOUTS),full_dispatch_allowed=False,test_dispatch_allowed=False,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        scope='exploratory pilot10; fixed E3-c architecture, no scientific selection or fairness claim')
    if set(cfg)!=set(expected) or any(type(cfg[k]) is not type(v) or cfg[k]!=v for k,v in expected.items()):
        raise ValueError('Frozen exploratory pilot10 protocol required')
    return cfg


def rule_for(layout):
    _, rules = cost.rules_config()
    if layout not in LAYOUTS: raise ValueError('Explicit road_only or frozen E5 gap layout required')
    return None if layout == 'road_only' else rules[layout]


def no_live_output(path):
    target = str(Path(path).resolve())
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            argv = [s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
            if (proc/'cwd').resolve() != ROOT or not any('htp_reproduction.' in s for s in argv): continue
            if any(v=='--output' and str(Path(argv[i+1]).resolve())==target for i,v in enumerate(argv[:-1])):
                raise RuntimeError('Source producer is still alive: '+target)
        except (OSError,UnicodeError): continue


def inputs(city, manifest, cost_run, cost_terminal, layout):
    """Replay cost inputs and authenticate its completed CPU verifier before training."""
    if city not in CITY_COUNTS: raise ValueError('Explicit supported pilot city required')
    cfg = protocol(); rule = rule_for(layout)
    manifest, cost_run, cost_terminal = map(cost.owned,(manifest,cost_run,cost_terminal))
    for path in (cost_run,cost_terminal): no_live_output(path)
    terminal = json.loads((cost_terminal/'run.json').read_text())
    build = json.loads((cost_run/'run.json').read_text())
    required = dict(kind=cost.KIND+'_verification',status='passed',city=city,seed=42,
        population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,training_dispatch_allowed=False,
        formal_hypothesis_result=False,actual_budget_matched=False,all_cost_arrays_replayed=True,
        selected_train_rows=CITY_COUNTS[city]['train']//10,source_run=str(cost_run),
        producer_git=build['git_revision'],producer_run_sha256=sha256(cost_run/'run.json'),
        experiment_id=cost_terminal.name)
    if any(type(terminal.get(k)) is not type(v) or terminal[k]!=v for k,v in required.items()):
        raise ValueError('Own passed pilot10 cost terminal required')
    # The original verifier checks all cost arrays against selected original GPS.
    replay = cost.verify(SimpleNamespace(run=cost_run,city=city,manifest=manifest,model=build['tokenizer_base']))
    if any(terminal.get(k)!=v for k,v in replay.items()):
        raise ValueError('Cost terminal differs from current original-input replay')
    dataset, ids = cost.training_population(city, manifest)
    evidence = dataset.source['evidence']
    verify_code(terminal,evidence,cost.code_paths())
    evidence.check(cost_run/'run.json',required['producer_run_sha256'])
    if evidence.record(cost_terminal/'run.json')!=terminal:
        raise ValueError('Cost terminal changed during input authentication')
    evidence.check(cost_run/'train_layout_costs.npz',build['output_sha256']['train_layout_costs.npz'])
    for name,digest in build['source_sha256'].items(): evidence.check(name,digest)
    for name,digest in build['source_code_sha256'].items(): evidence.check(ROOT/name,digest)
    evidence.check(ROOT/CONFIG)
    with np.load(cost_run/'train_layout_costs.npz',allow_pickle=False) as arrays:
        if not np.array_equal(arrays['traj_ids'],ids) or not np.array_equal(arrays['raw_rows'],dataset.indices):
            raise ValueError('Selected cost/training canonical IDs differ')
        supports = int(arrays['rq_tuples'][:,cost.VARIANTS.index(layout)].sum())
        points = int(arrays['observed_points'].sum())
    model_cfg = dataset.source['cfg']
    if model_cfg['batch_size']!=512 or model_cfg['optimizer']['n_epochs']!=100:
        raise ValueError('Original architecture/epoch budget required')
    evidence.recheck()
    return dataset, rule, dict(protocol=cfg,layout=layout,cost_run=str(cost_run),
        cost_run_sha256=required['producer_run_sha256'],cost_terminal=str(cost_terminal),
        cost_terminal_sha256=sha256(cost_terminal/'run.json'),
        population_manifest=str(manifest),population_manifest_sha256=sha256(manifest/'run.json'),
        quantized_supports_per_epoch=supports,observed_points_per_epoch=points)


def idle_unreserved(gpu):
    ancestors = set(); pid = os.getpid()
    while pid > 0 and pid not in ancestors:
        ancestors.add(pid)
        try: pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])
        except (OSError,ValueError): break
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) in ancestors: continue
        try:
            argv = [s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
            if (proc/'cwd').resolve()!=ROOT or not any('htp_reproduction.' in s for s in argv): continue
            declared = set()
            for i,v in enumerate(argv[:-1]):
                if v=='--gpu': declared.add(int(argv[i+1]))
                if v=='--gpus': declared.update(int(x) for x in argv[i+1].split(','))
            if gpu in declared: raise RuntimeError('GPU reserved by real worker argv: '+proc.name)
        except (OSError,ValueError,UnicodeError): continue
    return idle(gpu)


def fit_pilot10_e5(*, city, layout, manifest, cost_run, cost_terminal, gpu, output):
    rule = rule_for(layout)
    if type(gpu) is not int or gpu < 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Explicit single physical GPU visibility required')
    if Path.cwd().resolve()!=ROOT: raise ValueError('Authoritative workspace cwd required')
    protocol()
    output = cost.owned(output)
    if 'pilot10' not in output.name: raise ValueError('Independent pilot10 output ID required')
    rev, start = revision(), time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = dict(experiment_id=output.name, kind=KIND, experiment_scope='pilot10', population_policy=POLICY, data_fraction=.1,
        full_dispatch_allowed=False, test_dispatch_allowed=False, stage2_winner_verified=False, actual_budget_matched=False, layout=layout,
        status='running', city=city, seed=42, epochs=100, architecture='E3-c',
        rule=asdict(rule) if rule is not None else None,
        git_revision=rev, upstream_revision='66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75', output=str(output), gpu=gpu,
        started_utc=datetime.now(timezone.utc).isoformat(),
        protocol_path=str(ROOT/CONFIG), protocol_sha256=sha256(ROOT/CONFIG),
        logical_rank_batch=512, logical_ranks_per_update=4, effective_batch=2048,
        precision='BF16 autocast, FP32 parameters', formal_hypothesis_result=False,
        initialization=INITIALIZATION,
        source_code_sha256={p:sha256(ROOT/p) for p in code_paths()},
        invocation=dict(city=city,layout=layout,manifest=str(cost.owned(manifest)),cost_run=str(cost.owned(cost_run)),
            cost_terminal=str(cost.owned(cost_terminal)),gpu=gpu,output=str(output)),
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage3_e5_pilot10_training',
            '--city',city,'--layout',layout,'--manifest',str(cost.owned(manifest)),
            '--cost-run',str(cost.owned(cost_run)),'--cost-terminal',str(cost.owned(cost_terminal)),
            '--gpu',str(gpu),'--output',str(output)],
        resume_status='epoch state retained; no resume execution implemented',
        evaluation='Training only; no reconstruction/LLM/quality or fair-budget gate decision')
    dump_json(output/'run.json', record)
    try:
        with claim_gpus([gpu]):
            record['initial_idle'] = idle_unreserved(gpu)
            with cost.cpu_slot():
                dataset, rule, binding = inputs(city,manifest,cost_run,cost_terminal,layout)
                record.update(binding)
                source, policy = dataset.source, MicrobatchPolicy()
                evidence, cfg = source['evidence'], source['cfg']
                bank, bank_lengths = geometry_bank(source)
                record['capacity_preflight'] = capacity_audit(dataset,rule,policy)
            verify_code(record,evidence)
            road_file = source['data']/'road_emb_128d.pt'
            evidence.check(road_file, source['prepared']['source_sha256'][road_file.name])
            emb = torch.load(road_file, map_location='cpu', weights_only=True)
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            base, model = construct_model(cfg,emb,'E3-c')
            initial_encoder = base.encoder.conv_in.weight.detach().clone()
            initial_book = base.rq_quant.codebooks[0].codebook.weight.detach().clone()
            record.update(training_dataset_rows=len(dataset), pilot_train_population_verified=len(dataset),
                data_source_sha256=evidence.hashes.copy(), resolved_model_config=cfg,
                train_normalization=source['prepared']['normalization'], microbatch_policy=asdict(policy),
                initial_encoder_sha256=hashlib.sha256(initial_encoder.numpy().tobytes()).hexdigest(),
                initial_codebook_sha256=hashlib.sha256(initial_book.numpy().tobytes()).hexdigest(),
                model_parameters=sum(p.numel() for p in base.parameters()),
                model_state_tensors=len(base.state_dict()),road_embedding_sha256=sha256(road_file),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark)
            record['launch_idle_recheck'] = idle_unreserved(gpu)
            torch.cuda.manual_seed_all(42)
            model = model.train().cuda()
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
                if any(sum(layer)!=record['quantized_supports_per_epoch'] for layer in hits):
                    raise ValueError('Epoch RQ support count differs from authenticated pilot cost')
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
                    pilot_binding={k:record[k] for k in ('layout','population_manifest_sha256','cost_run_sha256','cost_terminal_sha256','protocol_sha256')},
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
            verify_code(record,evidence)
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



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city',choices=list(CITY_COUNTS),required=True)
    parser.add_argument('--layout',choices=LAYOUTS,required=True)
    for flag in ('manifest','cost-run','cost-terminal','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True)
    a=parser.parse_args()
    torch.set_num_threads(1)
    fit_pilot10_e5(**vars(a))


if __name__=='__main__': main()
