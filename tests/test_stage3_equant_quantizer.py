import torch

from htp_reproduction.stage3_equant_quantizer import FiniteScalarQuantizer, make_single_quantizer


def test_fsq_all_512_ids_round_trip_and_gradient():
    fsq = FiniteScalarQuantizer(dim=64)
    ids = torch.arange(512)[None]
    coords = fsq.indices_to_scalars(ids[0])
    torch.testing.assert_close(fsq.scalars_to_indices(coords), ids[0])
    torch.testing.assert_close(fsq.encode(ids), fsq.project_out(coords))
    assert torch.unique(coords, dim=0).shape == (512, 3)
    x = torch.randn(18, 64, generator=torch.Generator().manual_seed(42), requires_grad=True)
    q, packed, loss, _ = fsq(x)
    assert (q.shape, packed.shape, loss.item()) == ((18, 64), (18, 1), 0.)
    torch.testing.assert_close(q, fsq.encode(packed.T))
    q.square().mean().backward()
    assert torch.count_nonzero(x.grad)
    assert torch.count_nonzero(fsq.project_in.weight.grad)


def test_single_vq_reuses_original_htp_forward_and_lookups():
    vq = make_single_quantizer('vq512', 64)
    assert vq.n_embed == [512]
    x = torch.randn(18, 64, generator=torch.Generator().manual_seed(7), requires_grad=True)
    q, ids, loss, info = vq(x)
    assert q.shape == (18, 64) and ids.shape == (18, 1) and len(info) == 1
    torch.testing.assert_close(q, vq.encode(ids.T))
    (q.square().mean() + loss).backward()
    assert torch.count_nonzero(x.grad)
    assert torch.count_nonzero(vq.codebooks[0].codebook.weight.grad)
