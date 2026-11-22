"""Fit all E-detail heads on the authenticated E3-a native support."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, SPLITS, load_manifest
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_cost import cpu_slot
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_detail_pilot10_cache import read_split
from .stage3_e_detail_pilot10_e3a_features import KIND, VARIANT, sources as feature_sources
from .stage3_e_detail_pilot10_heads import OFFSET_SCALE_M
from .stage3_e_detail_pilot10_train import BATCH_TRIPS, EPOCHS, HEADS, paired_gates, run_head, utcnow


def load_cache(folder, city, digest):
    evidence = Evidence()
    evidence.check(folder / 'run.json', digest)
    record = json.loads((folder / 'run.json').read_bytes())
    if (record.get('kind') != KIND or record.get('status') != 'completed'
            or record.get('phase') != 'completed' or record.get('city') != city
            or record.get('variant') != VARIANT or record.get('seed') != 42
            or record.get('data_fraction') != .1 or record.get('population_policy') != POLICY
            or record.get('test_dispatch_allowed') is not False or record.get('trainable_steps') != 0
            or set(record.get('splits', {})) != set(SPLITS)):
        raise ValueError('Completed E3-a feature cache on its own frozen splits required')
    verify_code(record, evidence, paths=feature_sources())
    provenance = record['model_provenance']
    if (provenance['city'] != city or provenance['variant'] != VARIANT
            or provenance['epochs_verified'] != 100 or provenance['final_state_equals_epoch100'] is not True):
        raise ValueError('Own frozen E3-a terminal checkpoint required')
    population_path = owned(provenance['population_manifest'])
    evidence.check(population_path / 'run.json', provenance['population_manifest_sha256'])
    population, arrays, hashes = load_manifest(population_path, city)
    for path, expected in hashes.items():
        evidence.check(path, expected)
    counts = {split: len(arrays[split]['traj_ids']) for split in SPLITS}
    if (counts != provenance['counts'] or counts != record['selected_counts']
            or population['normalization'] != record['normalization']):
        raise ValueError('Feature splits or TRAIN normalization differ from frozen population')

    roads_path = (Path(population['source_data']) / 'rn/edge_info.csv').resolve()
    evidence.check(roads_path, record['source_sha256'][str(roads_path)])
    roads = pd.read_csv(roads_path)
    model_path = owned(provenance['training_run']) / 'model.pt'
    evidence.check(model_path, provenance['checkpoint_sha256'])
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    trunk = {name: state['dxy_head.0.' + name] for name in ('weight', 'bias')}
    width = record['decoder_hidden_dimensions']
    if (trunk['weight'].shape != (4 * width, width) or trunk['bias'].shape != (4 * width,)
            or any(x.dtype != torch.float32 or not bool(torch.isfinite(x).all()) for x in trunk.values())):
        raise ValueError('Frozen offset-head trunk disagrees with the E3-a decoder features')
    data = {split: read_split(folder, record['splits'][split], split, arrays[split]['traj_ids'],
                             width, len(roads), evidence) for split in SPLITS}
    return data, trunk, roads, record, evidence


def execute(args, out, common, run):
    data, trunk, roads, source, evidence = load_cache(owned(args.features), args.city, args.features_sha256)
    common.update(counts=source['selected_counts'], model_provenance=source['model_provenance'],
                  h2_review_sha256=source['h2_review_sha256'])
    run.update(common, phase='run_heads', source_sha256=evidence.hashes.copy())
    scale = np.asarray(source['meter_scale'], dtype=np.float64)
    if scale.shape != (2,) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError('Finite positive meter scale required')
    metrics = {}
    for head in HEADS:
        run['active_head'] = head
        dump_json(out / 'run.json', run)
        torch.manual_seed(42)
        folder = out / head
        metrics[head] = run_head(head, folder, data, trunk, roads, scale, common)
        run['head_runs'][head] = dict(path=str(folder), run_sha256=sha256(folder / 'run.json'))
    gates = out / 'paired_gates.json'
    dump_json(gates, paired_gates(metrics))
    run['paired_gates_sha256'] = sha256(gates)
    evidence.recheck()
    if any(sha256(ROOT / name) != digest for name, digest in common['source_code_sha256'].items()):
        raise ValueError('Detail trainer files changed during execution')
    run.update(status='completed', phase='completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--features-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('CPU runner requires empty CUDA visibility')
    torch.set_num_threads(1)
    git = revision()
    files = set(code_paths(__file__)) | {'third_party/htp/stage3_traj_generation.py',
                                        'third_party/htp/stage4_evaluation.py'}
    hashes = {name: sha256(ROOT / name) for name in sorted(files)}
    out = owned(args.output)
    with cpu_slot():
        out.mkdir(parents=True, exist_ok=False)
        common = dict(city=args.city, variant=VARIANT, source_features=str(owned(args.features)),
            source_features_sha256=args.features_sha256, git_revision=git, source_code_sha256=hashes,
            seed=42, head_initialization_seed=42, sample_seed=42042, flow_train_seed=42043,
            flow_mean_seed=42044, offset_scale_m=OFFSET_SCALE_M, device='cpu',
            torch_version=torch.__version__, precision='float32', cpu_threads=1, gpu_hours=0,
            heads=list(HEADS), epochs=EPOCHS, batch_trips=BATCH_TRIPS, tail_retained=True,
            optimizer='AdamW lr=.001 wd=.01 betas=(.9,.999) eps=1e-8 clipping=1 constant; final epoch',
            model_provenance_scope='Frozen E3-a decoded from observed full-trip RQ codes, route, count and times',
            data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False,
            formal_hypothesis_result=False,
            command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
        run = dict(common, kind='stage3_e_detail_pilot10_e3a_head_comparison', started_utc=utcnow(),
                   status='running', phase='authenticate_cache', head_runs={})
        dump_json(out / 'run.json', run)
        try:
            execute(args, out, common, run)
        except BaseException:
            run.update(status='failed', error=traceback.format_exc())
            raise
        finally:
            run.pop('active_head', None)
            run['ended_utc'] = utcnow()
            dump_json(out / 'run.json', run)


if __name__ == '__main__':
    main()
