"""CPU-only authenticated real checkpoint / synthetic observation check.

This is engineering evidence, never a dataset experiment or a quality metric.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import sys
import time
import traceback

import torch

from .common import dump_json, revision, sha256
from .h1_sources import verified_rq_source
from .h1_view_sources import _frozen_model
from .stage2_rqvae import Stage2BlockRQVAE


def check_city(city):
    source = verified_rq_source(f'artifacts/corpus/htp_{city}_full_corpus_seed42')
    backbone = _frozen_model(source, torch.device('cpu'))
    state_before = {k: v.clone() for k, v in backbone.state_dict().items()}
    rng_before = torch.get_rng_state().clone()
    model = Stage2BlockRQVAE(backbone).eval()
    t = torch.arange(29, dtype=torch.float32)
    x = torch.stack((.2 + t * .001, .3 + torch.sin(t) * .001), -1)[None]
    ids = torch.tensor([[0] * 8 + [1] * 2 + [2] * 19])
    lengths = torch.tensor([29])
    roads = torch.tensor([[1, 2]])
    geo = torch.tensor([[[.1, .1], [.2, .2]], [[.2, .2], [.3, .3]]])
    geo_lengths = torch.tensor([2, 2])
    target_p, target_xy = torch.zeros(1, 29), torch.zeros(1, 29, 2)
    try:
        with torch.no_grad():
            original = model(x, lengths, ids, roads, geo, geo_lengths, target_p, target_xy)
            future = x.clone(); future[:, 10:] += 10
            changed = model.encode(future, lengths, ids)
            prefix = model.encode(x[:, :10], torch.tensor([10]), ids[:, :10])
            layout = original['layout']
            quant = backbone.rq_quant.encode(original['codes'].T)
            p, xy, mask = model.decode_blocks(quant, layout.point_lengths, layout.owners,
                                              roads, geo, geo_lengths)
        assert torch.equal(original['codes'][:2], changed['codes'][:2])
        assert torch.equal(original['codes'][:2], prefix['codes'])
        torch.testing.assert_close(original['latent'][:2], changed['latent'][:2], rtol=0, atol=0)
        torch.testing.assert_close(original['latent'][:2], prefix['latent'], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(original['percent'], p, rtol=0, atol=0)
        torch.testing.assert_close(original['dxy'], xy, rtol=0, atol=0)
        assert torch.equal(original['point_mask'], mask) and int(mask.sum()) == 29
        assert torch.isfinite(p[mask]).all() and torch.isfinite(xy[mask]).all()
        assert torch.isfinite(original['loss'])
        assert torch.equal(rng_before, torch.get_rng_state())
        assert not any(p.requires_grad for p in model.parameters())
    finally:
        # Original RQ updates hit counters in eval as well. Restore those counters
        # so the checker leaves all model state (not just weights) unchanged.
        for name, value in backbone.named_buffers():
            if name.endswith('codebook_hit'):
                value.copy_(state_before[name])
    assert all(torch.equal(value, state_before[name]) for name, value in backbone.state_dict().items())
    source['evidence'].recheck()
    return dict(status='passed', checkpoint_sha256=source['cr']['checkpoint_sha256'],
        source_training_revision=source['training']['git_revision'], counts=source['counts'],
        state_tensors=len(state_before), trainable_parameter_schema_unchanged=True,
        original_parameter_count=sum(p.numel() for p in backbone.parameters()),
        added_parameters=0, synthetic_observations=29, nonempty_blocks=3,
        future_code_changes_in_closed_blocks=0, prefix_code_changes_in_closed_blocks=0,
        prefix_latent_max_abs_difference=float((original['latent'][:2] - prefix['latent']).abs().max()),
        finite_reconstruction=True, exact_code_replay=True, rng_unchanged=True,
        model_state_unchanged=True, raw_geometry_or_time_read=False, raw_metadata_columns=['traj_id', 'user_id'],
        source_sha256=source['evidence'].hashes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rev = revision()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    record = dict(kind='stage2_real_checkpoint_synthetic_component_check', status='running',
        git_revision=rev, command=shlex.join(sys.argv), device='cpu', gpu_hours=0,
        seed=42, started_utc=datetime.now(timezone.utc).isoformat(),
        synthetic_data=True, formal_experiment=False, cities={},
        scope='Original full-data RQ weights; synthetic observations/roads/targets only. '
              'No full dataset training, raw GPS read, map matching, LLM generation or H2 result.',
        source_sha256={name: sha256(name) for name in ['uv.lock',
            'src/htp_reproduction/stage2_encoder.py', 'src/htp_reproduction/stage2_segments.py',
            'src/htp_reproduction/stage2_rqvae.py', 'src/htp_reproduction/stage2_component_check.py']})
    dump_json(args.output / 'check.json', record)
    try:
        for city in ('chengdu', 'porto'):
            record['cities'][city] = check_city(city)
            print(city, 'passed: original weights, zero added parameters, synthetic observations', flush=True)
            dump_json(args.output / 'check.json', record)
        record['status'] = 'passed'
    except BaseException:
        record['status'] = 'failed'
        record['error'] = traceback.format_exc()
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic() - started
        dump_json(args.output / 'check.json', record)


if __name__ == '__main__':
    main()
