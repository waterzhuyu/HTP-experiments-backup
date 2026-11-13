import numpy as np
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM, load_upstream
from htp_reproduction.stage2_encoder import BlockCausalEncoder
from htp_reproduction.stage2_segments import (DURATION_EDGES_S, duration_code,
    duration_representative, point_block_ids, road_blocks)

load_upstream()
from model.unet import Encoder
from model.rq_quant import RQBottleneck


@pytest.fixture(scope='module')
def encoder():
    cfg = yaml.safe_load((UPSTREAM / 'config/chengdu/stage1_config.yaml').read_text())['Unet']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base = Encoder(ch=cfg['hidden_chs'], ch_multi=cfg['ch_multi'],
            num_res_blocks=cfg['num_res_blocks'], dropout=0.0)
    return BlockCausalEncoder(base).eval()


def observations(lengths):
    total = sum(lengths)
    t = torch.arange(total, dtype=torch.float32)
    x = torch.stack((torch.sin(t / 3), torch.cos(t / 5)), dim=-1)[None]
    ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))[None]
    return x, torch.tensor([total]), ids


@pytest.mark.parametrize('variant', ['E3-b', 'E3-c'])
def test_boundaries_revisits_empty_roads_exact_coverage_and_duration(variant):
    route = [0, 4, 0, 9, 12]
    occurrence = np.array([0] * 19 + [2] * 2 + [3] * 10)
    time = 100 + np.cumsum(np.arange(31) % 4)
    blocks = road_blocks(route, occurrence, time, variant=variant)
    assert [b.road_id for b in blocks if not b.count] == [4, 12]
    assert sum(b.duration_s for b in blocks) == time[-1] - time[0]
    assert sum(b.count for b in blocks) == 31
    ids = point_block_ids(blocks, 31)
    for i, block in enumerate(b for b in blocks if b.count):
        np.testing.assert_array_equal(ids[block.start:block.stop], i)
        assert np.all(occurrence[block.start:block.stop] == block.occurrence)
    assert [b.count for b in blocks] == ([8, 8, 3, 0, 2, 8, 2, 0] if variant == 'E3-b' else [19, 0, 2, 10, 0])


def test_duration_uses_incoming_interval_no_future_timestamp_or_endpoint_repair():
    full = road_blocks([1, 2], [0, 0, 1, 1], [10, 11, 20, 35], variant='E3-c')
    assert [b.duration_s for b in full] == [1, 24]
    prefix = road_blocks([1, 2], [0, 0, 1], [10, 11, 20], variant='E3-c')
    assert prefix[0] == full[0]
    assert prefix[1].duration_s == 9
    singleton = road_blocks([0], [0], [123.], variant='E3-c')[0]
    assert singleton.count == 1 and singleton.duration_s == 0
    assert duration_code(singleton.duration_s) == 0


@pytest.mark.parametrize('bad', ['route_float', 'occurrence_float', 'decreasing_occurrence',
    'decreasing_time', 'nonfinite_time', 'outside', 'count', 'empty', 'variant'])
def test_malformed_alignment_fails_without_dropping_points(bad):
    route, occurrence, time, variant = [0, 1], [0, 1], [10., 20.], 'E3-c'
    if bad == 'route_float': route = [0., 1.]
    elif bad == 'occurrence_float': occurrence = [0., 1.]
    elif bad == 'decreasing_occurrence': occurrence = [1, 0]
    elif bad == 'decreasing_time': time = [20., 10.]
    elif bad == 'nonfinite_time': time = [10., np.nan]
    elif bad == 'outside': occurrence = [0, 2]
    elif bad == 'count': time = [10.]
    elif bad == 'empty': route = []
    else: variant = 'E3-a'
    with pytest.raises(ValueError): road_blocks(route, occurrence, time, variant=variant)


def test_duration_bins_are_seconds_monotone_fixed_and_saturating():
    for k in range(16):
        assert duration_code(DURATION_EDGES_S[k]) == k
        assert duration_code(duration_representative(k)) == k
    assert duration_code(3600) == duration_code(1e9) == 15
    assert duration_representative(0) == 0
    for v in [np.nan, np.inf, -1, True, [10]]:
        with pytest.raises(ValueError): duration_code(v)
    for v in [-1, 16, 1., True]:
        with pytest.raises(ValueError): duration_representative(v)


@pytest.mark.parametrize('length', [1, 7, 8, 9, 17, 33])
def test_single_block_exact_original_encoder_and_length_reconstruction(encoder, length):
    x, lens, ids = observations([length])
    with torch.no_grad():
        actual = encoder(x, lens, ids)
        reference, n, bits, mask = encoder.backbone(x, lens)
    torch.testing.assert_close(actual.local_latents, reference, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual.pooled, reference.mean(1), atol=2e-6, rtol=2e-6)
    assert actual.latent_lengths.tolist() == [(length + 7) // 8]
    reconstructed = actual.latent_lengths.clone()
    for bit in reversed(actual.length_bits): reconstructed = 2 * reconstructed - bit.long()
    assert reconstructed.tolist() == [length]
    assert all(torch.equal(a, b) for a, b in zip(actual.length_bits, bits, strict=True))


def test_future_blocks_cannot_change_past_but_past_can_change_future(encoder):
    x, lens, ids = observations([9, 2, 17])
    future = x.clone(); future[:, 11:] += 100
    past = x.clone(); past[:, :9] *= -3
    with torch.no_grad():
        original = encoder(x, lens, ids).pooled
        changed_future = encoder(future, lens, ids).pooled
        changed_past = encoder(past, lens, ids).pooled
    torch.testing.assert_close(original[:2], changed_future[:2], atol=0, rtol=0)
    assert not torch.allclose(original[2:], changed_past[2:])


def test_future_input_gradient_zero_and_past_context_gradient_nonzero(encoder):
    x, lens, ids = observations([7, 11, 3]); x.requires_grad_(True)
    out = encoder(x, lens, ids).pooled
    grad = torch.autograd.grad(out[1].square().sum(), x, retain_graph=True)[0]
    assert torch.count_nonzero(grad[:, 18:]) == 0
    assert grad[:, :7].abs().sum() > 0
    assert grad[:, 7:18].abs().sum() > 0


def test_reencoding_closed_prefix_equal_and_open_block_recomputed(encoder):
    x, lens, ids = observations([9, 3, 19])
    with torch.no_grad():
        full = encoder(x, lens, ids).pooled
        closed = encoder(x[:, :12], torch.tensor([12]), ids[:, :12]).pooled
        opened = encoder(x[:, :10], torch.tensor([10]), ids[:, :10]).pooled
    torch.testing.assert_close(full[:2], closed, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(full[:1], opened[:1], atol=3e-6, rtol=3e-6)
    assert not torch.allclose(full[1], opened[1])


def test_batch_padding_other_trip_and_block_tail_do_not_change_features(encoder):
    a, la, ia = observations([1, 9, 2])
    b, lb, ib = observations([20, 13])
    x = torch.full((2, 40, 2), float('nan'))
    ids = torch.full((2, 40), -99, dtype=torch.long)
    x[0, :12], x[1, :33] = a[0], b[0]
    ids[0, :12], ids[1, :33] = ia[0], ib[0]
    with torch.no_grad():
        alone = encoder(a, la, ia)
        batched = encoder(x, torch.cat((la, lb)), ids)
        x[1, :33] += 1234
        changed = encoder(x, torch.cat((la, lb)), ids)
    torch.testing.assert_close(alone.pooled, batched.pooled[:3], atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(batched.pooled[:3], changed.pooled[:3], atol=0, rtol=0)
    assert batched.owners.tolist() == [0, 0, 0, 1, 1]
    assert batched.slots.tolist() == [0, 1, 2, 0, 1]
    assert batched.point_starts.tolist() == [0, 1, 10, 0, 20]
    assert batched.point_lengths.tolist() == [1, 9, 2, 20, 13]
    for row, size in zip(batched.local_latents, batched.latent_lengths, strict=True):
        assert torch.count_nonzero(row[size:]) == 0


def test_unchanged_parameter_schema_and_real_four_layer_rq_backward(encoder):
    state = encoder.backbone.state_dict()
    assert set(encoder.state_dict()) == {'backbone.' + key for key in state}
    cfg = yaml.safe_load((UPSTREAM / 'config/chengdu/stage1_config.yaml').read_text())['Unet']
    base = Encoder(ch=cfg['hidden_chs'], ch_multi=cfg['ch_multi'],
        num_res_blocks=cfg['num_res_blocks'], dropout=0.)
    base.load_state_dict(state, strict=True)
    pre = torch.nn.Linear(256, 64)
    rq = RQBottleneck(256, 64, 4, [8, 4, 2, 1], .25).train()
    x, lens, ids = observations([8, 3, 21]); x.requires_grad_(True)
    features = encoder(x, lens, ids)
    quant, codes, loss, info = rq(pre(features.pooled))
    assert codes.shape == (3, 4) and quant.shape == (3, 64)
    assert torch.all(codes >= 0) and torch.all(codes < torch.tensor([32, 64, 128, 256]))
    (loss + quant.square().mean()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert all(book.codebook.weight.grad.abs().sum() > 0 for book in rq.codebooks)


@pytest.mark.parametrize('bad', ['skip', 'negative', 'decreasing', 'float_ids', 'zero_length', 'long_length', 'nan'])
def test_encoder_rejects_invalid_layout(encoder, bad):
    x, lengths, ids = observations([3, 5])
    if bad == 'skip': ids[0, 3:] = 2
    elif bad == 'negative': ids[0, 0] = -1
    elif bad == 'decreasing': ids[0, -1] = 0
    elif bad == 'float_ids': ids = ids.float()
    elif bad == 'zero_length': lengths[:] = 0
    elif bad == 'long_length': lengths[:] = 9
    else: x[0, 0, 0] = float('nan')
    with pytest.raises(ValueError): encoder(x, lengths, ids)
