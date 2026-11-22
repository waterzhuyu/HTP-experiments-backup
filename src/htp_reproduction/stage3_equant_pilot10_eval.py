"""Measure code-channel rate, utilization and frozen native-VAL reconstruction."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import shapely
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_generation_decode import inverse_gps
from .stage2_native_data import collate_native
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_pilot10_task_corpus import pin
from .stage2_vector_check import geometry_bank
from .stage3_e5_pilot10_reconstruction import error_summary, matched_sl_errors, point_errors
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_equant_pilot10_train import CODE_COUNT, EPOCHS, METHODS, SAVE_EPOCHS, VARIANTS, models


def load_arm(a, data, val_ids):
    e, cfg = data['evidence'], data['cfg']
    base = owned(a.tokenizer)
    rq, original, proof = load_terminal_pilot10(base, city=a.city, variant=a.variant, manifest_path=a.manifest)
    pin(e, original['evidence'].hashes)
    baseline = e.record(base / 'run.json')
    if (not np.array_equal(original['ids']['validation'], val_ids)
            or original['prepared']['normalization'] != data['prepared']['normalization']):
        raise ValueError('Original RQ uses a different fixed VAL or TRAIN-only normalization')
    if a.equant_run is None:
        return rq, 'rq', proof
    root = owned(a.equant_run)
    e.check(root / 'run.json', a.equant_sha256)
    r = e.record(root / 'run.json')
    expected = dict(kind='stage3_equant_pilot10_training', status='completed', seed=42, test_dispatch_allowed=False,
                    city=a.city, variant=a.variant, manifest=str(owned(a.manifest)), completed_epochs=EPOCHS,
                    manifest_sha256=proof['population_manifest_sha256'], initial_shared_encoder_sha256=
                    baseline['initial_encoder_sha256'], resolved_model_config=cfg,
                    normalization=original['prepared']['normalization'], code_width=1, vocabulary_size=CODE_COUNT,
                    optimizer_steps=baseline['optimizer_steps'], input_rows=baseline['training_dataset_rows'])
    if any(r.get(k) != v for k, v in expected.items()) or r['quantizer'] not in METHODS or r['gpu_hours'] <= 0:
        raise ValueError('Own completed quantizer training with matching RQ budget and source required')
    module = ROOT / 'src/htp_reproduction/stage3_equant_pilot10_train.py'
    verify_code(r, e, paths=code_paths(module))
    for name, checksum in r['source_sha256'].items():
        if original['evidence'].hashes.get(name) != checksum:
            raise ValueError('TRAIN data differs from the original RQ source')
    journal = root / 'epochs.jsonl'
    e.check(journal, r['epochs_sha256'])
    ledger = [json.loads(line) for line in journal.read_text().splitlines()]
    if (len(ledger) != EPOCHS or any(x['epoch'] != i or x['train_rows'] != r['input_rows']
            or x['optimizer_steps'] != i * r['updates_per_epoch']
            or x['codebook']['observed_codes'] != proof['quantized_supports_per_epoch']
            for i, x in enumerate(ledger, 1)) or ledger[-1] != r['last_epoch']):
        raise ValueError('Incomplete per-epoch quantizer support or optimizer journal')
    if [x['epoch'] for x in r['checkpoints']] != list(SAVE_EPOCHS):
        raise ValueError('Missing training checkpoints')
    for item in r['checkpoints']:
        path = root / 'checkpoints' / f'epoch_{item["epoch"]:03d}' / 'training.pt'
        if item['path'] != str(path):
            raise ValueError('Checkpoint path differs')
        e.check(path, item['sha256'])
    final = root / 'model.pt'
    e.check(final, r['model_sha256'])
    state = torch.load(final, map_location='cpu', weights_only=True)
    checkpoint = torch.load(r['checkpoints'][-1]['path'], map_location='cpu', weights_only=False)
    if (checkpoint['epoch'] != EPOCHS or checkpoint['optimizer_steps'] != r['optimizer_steps']
            or state.keys() != checkpoint['model'].keys()
            or any(not torch.equal(v, checkpoint['model'][k]) for k, v in state.items())):
        raise ValueError('Export differs from the final epoch training state')
    emb = data['data'] / 'road_emb_128d.pt'
    e.check(emb, r['road_embedding_sha256'])
    backbone, model = models(cfg, torch.load(emb, map_location='cpu', weights_only=True), a.variant, r['quantizer'])
    backbone.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), r['quantizer'], r


@torch.inference_mode()
def reconstruct(model, item, variant, roads, bank, bank_lengths, cfg, norm):
    r = item['record']
    b = collate_native([item], variant='E3-c' if variant == 'E3-a' else variant, mbr=cfg['mbr'],
                       z_score=norm, road_geo=bank, road_geo_lens=bank_lengths)['model_inputs']
    road_inputs = (b['road_seq'], b['road_gps'], b['road_gps_len'])
    n = len(r['gps_seq'])
    if variant == 'E3-a':
        q, lens = model.encode(b['x'], b['lengths'], *road_inputs, b['target_dxy'], b['target_percent'])
        ids = q['code'][0, :int(lens[0])]
        p, xy, number = model.decode(ids, lens, q['lens_type'], *road_inputs)
        if int(number[0]) != n:
            raise ValueError('Stride decoder does not reconstruct the exact native point count')
        p, xy = p[0, :n], xy[0, :n]
    else:
        data = model.encode(b['x'], b['lengths'], b['block_ids'])
        ids, layout = data['codes'], data['layout']
        quants = model.backbone.rq_quant.encode(ids.T)
        p, xy, mask = model.decode_blocks(quants, layout.point_lengths, layout.owners, *road_inputs)
        p, xy = p[mask], xy[mask]
    if len(p) != n or xy.shape != (n, 2):
        raise ValueError('Frozen decoder must reassemble exactly the native point count')
    row = dict(traj_id=int(r['traj_id']), gen_road_seq=np.asarray(r['path']), real_road_seq=[],
               pred_percent=p.numpy(), pred_dxy=xy.numpy())
    return inverse_gps([row], norm, roads)[0]['gps_traj'], ids.numpy()


def empirical_bits(counts):
    values = np.asarray(list(counts.values()), dtype=np.float64)
    probs = values / values.sum()
    return float(-(probs * np.log2(probs)).sum())


def execute(a, output, record):
    val = PilotNativeDataset(a.city, a.manifest, 'validation')
    s = val.source
    val_ids = np.asarray([int(row['traj_id']) for row in val.records], dtype=np.int64)
    model, method, proof = load_arm(a, s, val_ids)
    base = model if a.variant == 'E3-a' else model.backbone
    sizes = base.rq_quant.n_embed
    bits = sum(math.ceil(math.log2(n)) for n in sizes)
    norm = s['prepared']['normalization']
    bank, bank_lengths = geometry_bank(s)
    road_path = s['data'] / 'rn/edge_info.csv'
    s['evidence'].check(road_path, s['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(road_path)
    geometries = [np.asarray(shapely.from_wkt(x).coords) for x in roads.geometry]
    ids, errors, local = [], [], []
    usage = [Counter() for _ in sizes]
    joint_counts = Counter()
    log = output / 'per_trip.jsonl'
    with log.open('x') as journal:
        for item in val:
            r = item['record']
            gps, code = reconstruct(model, item, a.variant, roads, bank, bank_lengths, s['cfg'], norm)
            if (code.ndim != 2 or not len(code) or code.shape[1] != len(sizes)
                    or np.any(code < 0) or any(np.any(code[:, i] >= size) for i, size in enumerate(sizes))):
                raise ValueError('Validation code lies outside the trained codebook')
            e_m = point_errors(r['gps_seq'], gps)
            sl = matched_sl_errors(r['gps_seq'], gps, r['path'], item['occurrence'], geometries)
            errors.append(e_m)
            local.append(sl)
            ids.append(int(r['traj_id']))
            for i, hist in enumerate(usage):
                hist.update(code[:, i].tolist())
            joint_counts.update(map(tuple, code.tolist()))
            row = dict(traj_id=ids[-1], points=len(e_m), supports=len(code), code_symbols=int(code.size),
                       nominal_code_bits=bits * len(code), gps_mse_m2=float(np.mean(e_m ** 2)),
                       s_mse_m2=float(np.mean(sl[:, 0] ** 2)), l_mse_m2=float(np.mean(sl[:, 1] ** 2)))
            journal.write(json.dumps(row, allow_nan=False) + '\n')
            if len(ids) % 256 == 0:
                journal.flush()
                print(json.dumps(dict(quantizer=method, val_trips=len(ids))), flush=True)
    if not np.array_equal(ids, val_ids):
        raise ValueError('Exact canonical validation IDs required')
    distortion = np.concatenate(local)
    count = sum(joint_counts.values())
    marginal = [{name: value for name, value in dict(book_size=n, used_codes=len(h),
                  max_share=max(h.values()) / count, entropy_bits=empirical_bits(h),
                  perplexity=2. ** empirical_bits(h), histogram=[h[j] for j in range(n)]).items()}
                for h, n in zip(usage, sizes, strict=True)]
    s['evidence'].recheck()
    record.update(method=method, model_provenance=proof, processed_trips=len(ids), source_sha256=s['evidence'].hashes,
                  metrics=dict(gps=error_summary(errors), s_rmse_m=float(np.sqrt(np.mean(distortion[:, 0] ** 2))),
                  l_rmse_m=float(np.sqrt(np.mean(distortion[:, 1] ** 2))), supports=count,
                  code_symbols_per_trip=count * len(sizes) / len(ids), nominal_bits_per_support=bits,
                  nominal_bits_per_trip=count * bits / len(ids), joint_used_tuples=len(joint_counts),
                  joint_entropy_bits=empirical_bits(joint_counts), codebooks=marginal),
                  per_trip_sha256=sha256(log))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', required=True, choices=('chengdu', 'porto'))
    p.add_argument('--variant', required=True, choices=VARIANTS)
    for name in ('tokenizer', 'manifest', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--equant-run', type=Path)
    p.add_argument('--equant-sha256')
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or bool(a.equant_run) != bool(a.equant_sha256):
        p.error('CPU only; supply both trained checkpoint run and receipt SHA for VQ/FSQ')
    torch.set_num_threads(1)
    output = owned(a.output)
    output.mkdir(parents=True, exist_ok=False)
    files = set(code_paths(__file__)) | {'third_party/htp/stage3_traj_generation.py'}
    code = {n: sha256(ROOT / n) for n in sorted(files)}
    r = dict(kind='stage3_equant_pilot10_rate_distortion', status='running', seed=42, gpu_hours=0, split='validation',
             population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False, variant=a.variant, city=a.city,
             support='Native route/count/time oracle; code channel only, excludes route and timing metadata',
             git_revision=revision(), source_code_sha256=code, started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(output / 'run.json', r)
    try:
        execute(a, output, r)
        if any(sha256(ROOT / n) != d for n, d in code.items()):
            raise ValueError('E-quant reconstruction source changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output / 'run.json', r)


if __name__ == '__main__':
    main()
