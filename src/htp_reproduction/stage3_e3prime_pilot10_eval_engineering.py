"""Exercise the E3′ paired evaluator on authenticated native samples from both splits."""
import argparse
import copy
import hashlib
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import pandas as pd
import torch

from .common import dump_json, revision, sha256
from .stage234_pilot10 import PilotNativeDataset
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_train import construct_model
from .stage2_vector_check import geometry_bank
from .stage3_e3prime_pilot10_eval import collect_split, compare_splits
from .stage3_e3prime_pilot10_model import ARMS, LAYOUTS, SpeedConditionedRQVAE, collate_pair
from .stage3_e3prime_pilot10_model_smoke import sampled_rows, tensor_digest, verify_alignment
from .stage3_e3prime_pilot10_source import load_prior
from .stage3_e5_pilot10_training import code_paths


def snapshot(dataset, labels, count):
    indices = np.linspace(0, len(dataset) - 1, count, dtype=np.int64)
    if len(np.unique(indices)) != count:
        raise ValueError('Requested engineering split exceeds frozen observations')
    return [dataset[int(i)] for i in indices], {name: values[indices] for name, values in labels.items()}


def fit_arms(variant, rows, *, city, table, native, cfg, embedding):
    torch.manual_seed(42)
    base, _ = construct_model(cfg, embedding, variant)
    template = SpeedConditionedRQVAE(base, variant).train()
    batch, inputs = collate_pair(rows, table=table, city=city, variant=variant, **native)
    models, evidence = {}, {}
    for arm in ARMS:
        model = copy.deepcopy(template)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
        losses = []
        for step in range(2):
            torch.manual_seed(42 + step)
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch, speed=inputs[arm])
            verify_alignment(out, batch)
            if not torch.isfinite(out['loss']):
                raise FloatingPointError('Nonfinite paired loss')
            out['loss'].backward()
            optimizer.step()
            losses.append(float(out['loss'].detach()))
        evidence[arm] = dict(loss_by_step=losses, trained_state_sha256=tensor_digest(model.state_dict()))
        models[arm] = model.eval().requires_grad_(False)
    a, r = (evidence[arm] for arm in ARMS)
    if a['loss_by_step'][0] != r['loss_by_step'][0] or a['trained_state_sha256'] == r['trained_state_sha256']:
        raise ValueError('Engineering model runs did not exercise matched initialization and distinct updates')
    return models, evidence


def execute(args, output, run):
    torch.set_num_threads(1)
    manifest = owned(args.manifest)
    table, labels, prior, prior_hashes = load_prior(
        args.prior, city=args.city, sha256=args.prior_sha256, manifest=manifest,
    )
    data = PilotNativeDataset(args.city, manifest, 'train')
    source = data.source
    fitting = sampled_rows(data)
    train, train_labels = snapshot(data, labels['train'], 64)
    city_train = len(data)
    del data
    data = PilotNativeDataset(args.city, manifest, 'validation')
    val, val_labels = snapshot(data, labels['validation'], 32)
    city_val = len(data)
    del data
    bank, lens = geometry_bank(source)
    cfg = source['cfg']
    embedding_path = source['data'] / 'road_emb_128d.pt'
    embedding = torch.load(embedding_path, weights_only=True, map_location='cpu')
    roads = pd.read_csv(source['data'] / 'rn/edge_info.csv')
    native = dict(mbr=cfg['mbr'], z_score=source['prepared']['normalization'],
                  road_geo=bank, road_geo_lens=lens)
    table = table['typical_mps']
    run.update(results={}, frozen_population=dict(train=city_train, validation=city_val),
               manifest_sha256=sha256(manifest / 'run.json'), prior=prior,
               prior_sources_sha256=prior_hashes, native_sources_sha256=source['evidence'].hashes,
               embedding_sha256=sha256(embedding_path), model_config=cfg, normalization=native['z_score'],
               feature_population_id_sha256={key: hashlib.sha256(lab['traj_ids'].astype('<i8').tobytes()).hexdigest()
                   for key, lab in [('train', train_labels), ('validation', val_labels)]})
    for variant in LAYOUTS:
        models, fit = fit_arms(variant, fitting, city=args.city, table=table, native=native,
                               cfg=cfg, embedding=embedding)
        args_common = dict(city=args.city, variant=variant, table=table, native=native, roads=roads)
        train_features = collect_split(models, train, train_labels, validation=False, **args_common)
        val_features = collect_split(models, val, val_labels, validation=True, **args_common)
        scores = compare_splits(train_features, val_features)
        run['results'][variant] = dict(fit=fit, **scores)
        dump_json(output / 'run.json', run)
        print(f'{args.city} {variant}: 64 TRAIN probe rows and 32 VAL rows evaluated', flush=True)
    source['evidence'].recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=('chengdu', 'porto'))
    for arg in ('manifest', 'prior', 'prior-sha256', 'output'):
        p.add_argument('--' + arg, required=True)
    args = p.parse_args()
    git = revision()
    output = owned(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    run = dict(kind='stage3_e3prime_pilot10_eval_engineering', city=args.city, git_revision=git,
               status='running', scope='sampled evaluator exercise', formal_hypothesis_result=False,
               stage2_winner_verified=False, test_dispatch_allowed=False, predeclared_check_only=True,
               device='cpu', precision='float32', cpu_threads=1, seed=42, data_fraction=.1,
               source_code_sha256={name: sha256(name) for name in code_paths(Path(__file__))},
               command=shlex.join(sys.orig_argv), config=vars(args))
    dump_json(output / 'run.json', run)
    try:
        execute(args, output, run)
        run['status'] = 'completed'
    except Exception as error:
        run.update(status='failed', error=repr(error))
        raise
    finally:
        run['seconds'] = time.monotonic() - started
        dump_json(output / 'run.json', run)


if __name__ == '__main__':
    main()
