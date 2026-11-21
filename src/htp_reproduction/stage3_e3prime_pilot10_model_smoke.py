"""Exercise both E3′ arms on real frozen TRAIN and VAL rows, on one CPU thread."""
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
from .stage2_generation_decode import inverse_gps
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_train import construct_model
from .stage2_vector_check import geometry_bank
from .stage3_e3prime_pilot10_model import ARMS, LAYOUTS, SpeedConditionedRQVAE, collate_pair
from .stage3_e3prime_pilot10_pair import CODEBOOK_SIZES
from .stage3_e3prime_pilot10_source import load_prior
from .stage3_e5_pilot10_reconstruction import error_summary, point_errors
from .stage3_e5_pilot10_training import code_paths


def tensor_digest(named_tensors):
    digest = hashlib.sha256()
    for name, tensor in named_tensors.items():
        buffer = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((name, buffer.shape, str(buffer.dtype))).encode())
        digest.update(buffer.tobytes())
    return digest.hexdigest()


def sampled_rows(dataset):
    indexes = [0, len(dataset) // 3, 2 * len(dataset) // 3, len(dataset) - 1]
    if len(set(indexes)) != 4:
        raise ValueError('Expected four distinct frozen rows per split')
    return [dataset[i] for i in indexes]


def verify_alignment(out, batch):
    valid = torch.arange(batch['x'].shape[1])[None] < batch['lengths'][:, None]
    owners, columns = torch.nonzero(valid, as_tuple=True)
    if not torch.equal(owners, out['point_owner']) or not torch.equal(columns, out['point_position']):
        raise ValueError('Decoder outputs differ from original row-major point positions')
    active_blocks = batch['block_ids'].gather(1, (batch['lengths'] - 1)[:, None]).flatten() + 1
    codes = out['codes']
    if (codes.shape != (int(active_blocks.sum()), 4) or (codes < 0).any()
            or (codes >= torch.tensor(CODEBOOK_SIZES)).any()):
        raise ValueError('Every original block must retain one legal four-layer RQ tuple')


@torch.inference_mode()
def validate(model, batch, speeds, rows, norm, roads):
    out = model(**batch, speed=speeds)
    verify_alignment(out, batch)
    vectors = model.backbone.rq_quant.encode(out['codes'].T)
    percent, dxy, mask = model.decode_conditioned(
        vectors, out['layout'], batch['decoder_typical'], batch['road_seq'],
        batch['road_gps'], batch['road_gps_len'],
    )
    torch.testing.assert_close(out['percent'][mask], percent[mask], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out['dxy'][mask], dxy[mask], atol=1e-5, rtol=1e-5)
    decoded = []
    for i, native in enumerate(rows):
        row = native['record']
        points = out['point_owner'] == i
        decoded.append(dict(traj_id=int(row['traj_id']), gen_road_seq=np.asarray(row['path']),
                            real_road_seq=[], pred_percent=percent[mask][points].numpy(),
                            pred_dxy=dxy[mask][points].numpy()))
    gps = inverse_gps(decoded, norm, roads)
    errors = [point_errors(row['record']['gps_seq'], pred['gps_traj'])
              for row, pred in zip(rows, gps, strict=True)]
    return dict(gps_smoke=error_summary(errors), blocks=len(out['codes']), val_trips=len(rows),
                codebook_lookup_round_trip=True, loss=float(out['loss']))


def smoke_layout(variant, args, table, train, val, cfg, norm, bank, lens, emb, roads):
    torch.manual_seed(42)
    backbone, _ = construct_model(cfg, emb, variant)
    template = SpeedConditionedRQVAE(backbone, variant)
    init_sha = tensor_digest(template.state_dict())
    if template.speed_in.weight.count_nonzero() or template.prior_in.weight.count_nonzero():
        raise ValueError('New columns must start identically at zero')
    native = dict(mbr=cfg['mbr'], z_score=norm, road_geo=bank, road_geo_lens=lens)
    train_batch, train_speeds = collate_pair(train, table=table, city=args.city, variant=variant, **native)
    val_batch, val_speeds = collate_pair(val, table=table, city=args.city, variant=variant, **native)
    if torch.equal(train_speeds['absolute'], train_speeds['relative']):
        raise ValueError('The selected real observations must exercise the speed contrast')
    result = dict(initial_state_sha256=init_sha, arms={})
    first = None
    for arm in ARMS:
        model = copy.deepcopy(template).train()
        if tensor_digest(model.state_dict()) != init_sha:
            raise ValueError('Arms must start from byte-identical weights and buffers')
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
        grads, losses = [], []
        for step in range(2):
            # Separate arm calls receive exactly the same dropout RNG schedule.
            torch.manual_seed(42 + step)
            opt.zero_grad(set_to_none=True)
            out = model(**train_batch, speed=train_speeds[arm])
            verify_alignment(out, train_batch)
            if not torch.isfinite(out['loss']):
                raise FloatingPointError('Paired forward loss is nonfinite')
            losses.append(float(out['loss'].detach()))
            if step == 0:
                if first is None:
                    first = (out['codes'].detach().clone(), losses[-1])
                elif not torch.equal(out['codes'], first[0]) or losses[-1] != first[1]:
                    raise ValueError('Zero-column arms differ before the first shared update')
            out['loss'].backward()
            columns = [model.speed_in.weight.grad, model.prior_in.weight.grad]
            if any(g is None or not torch.isfinite(g).all() or not g.count_nonzero() for g in columns):
                raise ValueError('Both new projections must receive finite nonzero gradients')
            grads.append([float(g.norm()) for g in columns])
            opt.step()
        if not model.speed_in.weight.count_nonzero() or not model.prior_in.weight.count_nonzero():
            raise ValueError('Both new projections must train')
        result['arms'][arm] = dict(
            optimizer_steps=2, train_trips=len(train), train_points=int(train_batch['lengths'].sum()),
            loss_by_step=losses, gradient_norms_speed_prior=grads,
            trained_columns_sha256=tensor_digest(dict(speed=model.speed_in.weight, prior=model.prior_in.weight)),
            validation=validate(model.eval(), val_batch, val_speeds[arm], val, norm, roads),
        )
    if result['arms']['absolute']['trained_columns_sha256'] == result['arms']['relative']['trained_columns_sha256']:
        raise ValueError('The speed-column treatment produced identical parameter updates')
    return result


def execute(args, output, record):
    torch.set_num_threads(1)
    manifest = owned(args.manifest)
    table, _, proof, sources = load_prior(args.prior, city=args.city, sha256=args.prior_sha256,
                                         manifest=manifest)
    data = PilotNativeDataset(args.city, manifest, 'train')
    source = data.source
    train = sampled_rows(data)
    population_train = len(data)
    del data
    data = PilotNativeDataset(args.city, manifest, 'validation')
    val = sampled_rows(data)
    population_val = len(data)
    del data
    table = table['typical_mps']
    cfg = source['cfg']
    norm = source['prepared']['normalization']
    bank, lens = geometry_bank(source)
    emb_path = source['data'] / 'road_emb_128d.pt'
    emb = torch.load(emb_path, map_location='cpu', weights_only=True)
    roads = pd.read_csv(source['data'] / 'rn/edge_info.csv')
    record.update(prior_proof=proof, prior_sha256=args.prior_sha256, population=dict(
        train=population_train, validation=population_val), sampled_four_per_split=True,
        manifest=str(manifest), manifest_sha256=sha256(manifest / 'run.json'),
        prior_sources_sha256=sources, native_sources_sha256=source['evidence'].hashes,
        embedding_sha256=sha256(emb_path), resolved_model_config=cfg, train_normalization=norm,
        sample_ids_sha256={split: hashlib.sha256(np.asarray(
            [row['record']['traj_id'] for row in rows], dtype='<i8').tobytes()).hexdigest()
            for split, rows in [('train', train), ('validation', val)]}, results={})
    for variant in LAYOUTS:
        result = smoke_layout(variant, args, table, train, val, cfg, norm, bank, lens, emb, roads)
        record['results'][variant] = result
        dump_json(output / 'run.json', record)
        print(f'{args.city} {variant}: both arms passed real TRAIN/VAL checks', flush=True)
    source['evidence'].recheck()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--prior-sha256', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    commit = revision()
    output = owned(args.output)
    output.mkdir(parents=True, exist_ok=False)
    paths = code_paths(Path(__file__))
    started = time.monotonic()
    record = dict(kind='stage3_e3prime_pilot10_model_smoke', city=args.city, status='running',
                  seed=42, git_revision=commit, output=str(output), command=shlex.join(sys.orig_argv),
                  data_fraction=.1, test_dispatch_allowed=False, stage2_winner_verified=False,
                  formal_hypothesis_result=False, device='cpu', cpu_threads=1, precision='fp32',
                  optimizer=dict(type='AdamW', learning_rate=1e-4, weight_decay=.01, steps_per_arm=2),
                  source_code_sha256={path: sha256(path) for path in paths}, config=vars(args))
    dump_json(output / 'run.json', record)
    try:
        execute(args, output, record)
        record['status'] = 'completed'
    except Exception as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        record['seconds'] = time.monotonic() - started
        dump_json(output / 'run.json', record)


if __name__ == '__main__':
    main()
