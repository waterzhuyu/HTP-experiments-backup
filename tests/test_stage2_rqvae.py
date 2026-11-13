import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM, load_upstream
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE

load_upstream()
from model.rqvae import RQVAE


@pytest.fixture
def model():
    cfg = yaml.safe_load((UPSTREAM / 'config/chengdu/stage1_config.yaml').read_text())
    cfg['dropout'] = 0.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base = RQVAE(cfg, torch.randn(3, 128))
    return Stage2BlockRQVAE(base).eval()


def sample():
    t = torch.arange(21, dtype=torch.float32)
    x = torch.stack((.2 + .001 * t, .3 + .002 * t), dim=-1)[None].repeat(2, 1, 1)
    x[1, 5:] = float('nan')
    ids = torch.tensor([[0] * 8 + [1] * 13, [0] * 2 + [1] * 3 + [-1] * 16])
    geo = torch.tensor([[[.1, .1], [.2, .2], [.3, .3]],
                        [[.3, .3], [.4, .4], [float('nan')] * 2],
                        [[.5, .5], [.6, .6], [float('nan')] * 2]])
    return dict(x=x, lengths=torch.tensor([21, 5]), block_ids=ids,
        road_seq=torch.tensor([[1, 2], [3, 0]]), road_gps=geo,
        road_gps_len=torch.tensor([3, 2, 2]), target_percent=x[..., 0].clone(),
        target_dxy=x.clone())


def test_full_size_backbone_reconstruction_backward_and_one_optimizer_step(model):
    batch = sample()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    result = model(**batch)
    assert result['codes'].shape == (4, 4)
    assert result['point_mask'].sum() == 26
    assert result['layout'].point_lengths.tolist() == [8, 13, 2, 3]
    torch.testing.assert_close(result['loss'], result['percent_loss'] + result['dxy_loss'] + result['quant_loss'])
    result['loss'].backward()
    for module in [model.backbone.encoder.conv_in, model.backbone.rq_pre_quant_linear,
                   model.backbone.rq_post_quant_linear, model.backbone.percent_head,
                   model.backbone.dxy_head, model.backbone.road_emb]:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    before = model.backbone.percent_head[0].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.backbone.percent_head[0].weight)
    assert set(model.state_dict()) == {'backbone.' + k for k in model.backbone.state_dict()}


def test_code_replay_identical_and_decoder_targets_not_encoder_inputs(model):
    batch = sample()
    with torch.no_grad():
        first = model(**batch)
        codes = first['codes']
        quant = model.backbone.rq_quant.encode(codes.T)
        layout = first['layout']
        p, xy, mask = model.decode_blocks(quant, layout.point_lengths, layout.owners,
            batch['road_seq'], batch['road_gps'], batch['road_gps_len'])
        batch['target_percent'] *= 100
        batch['target_dxy'] *= -10
        second = model(**batch)
    torch.testing.assert_close(p, first['percent'], rtol=0, atol=0)
    torch.testing.assert_close(xy, first['dxy'], rtol=0, atol=0)
    assert torch.equal(mask, first['point_mask'])
    assert torch.equal(codes, second['codes'])
    assert not torch.isclose(first['loss'], second['loss'])


def test_decoder_batch_padding_does_not_modify_valid_predictions(model):
    batch = sample()
    with torch.no_grad():
        encoded = model.encode(batch['x'], batch['lengths'], batch['block_ids'])
        layout = encoded['layout']
        all_p, all_xy, all_mask = model.decode_blocks(encoded['quant'], layout.point_lengths,
            layout.owners, batch['road_seq'], batch['road_gps'], batch['road_gps_len'])
        for i, n in enumerate(layout.point_lengths.tolist()):
            p, xy, mask = model.decode_blocks(encoded['quant'][i:i+1], layout.point_lengths[i:i+1],
                layout.owners[i:i+1], batch['road_seq'], batch['road_gps'], batch['road_gps_len'])
            torch.testing.assert_close(p[0, :n], all_p[i, :n], rtol=3e-5, atol=3e-5)
            torch.testing.assert_close(xy[0, :n], all_xy[i, :n], rtol=3e-5, atol=3e-5)
            assert mask.sum() == n


def test_single_eight_point_block_matches_original_rqvae(model):
    batch = sample()
    # One block -> exactly one original latent, no pooling compression change.
    x = batch['x'][:1, :8]
    lengths = torch.tensor([8])
    road = batch['road_seq'][:1]
    geo, geo_n = batch['road_gps'][:2, :2].clone(), torch.tensor([2, 2])
    target_p, target_xy = batch['target_percent'][:1, :8], batch['target_dxy'][:1, :8]
    with torch.no_grad():
        ref = model.backbone(x, lengths, road, geo, geo_n, target_xy, target_p)
        out = model(x, lengths, torch.zeros((1, 8), dtype=torch.long), road, geo, geo_n, target_p, target_xy)
    assert torch.equal(ref['code'][:, 0], out['codes'])
    for key in ['recon_loss', 'quant_loss', 'percent_loss', 'dxy_loss']:
        torch.testing.assert_close(ref[key], out[key], rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize('bad', ['target_shape', 'nonfinite_target', 'road_padding', 'road_range', 'geometry_count'])
def test_invalid_reconstruction_contract_fails(model, bad):
    batch = sample()
    if bad == 'target_shape': batch['target_percent'] = batch['target_percent'][:, :-1]
    elif bad == 'nonfinite_target': batch['target_dxy'][0, 0, 0] = float('inf')
    elif bad == 'road_padding': batch['road_seq'][0] = torch.tensor([0, 1])
    elif bad == 'road_range': batch['road_seq'][0, 0] = 4
    else: batch['road_gps_len'][0] = 4
    with pytest.raises(ValueError): model(**batch)
