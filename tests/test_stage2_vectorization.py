import copy

import pytest
import torch

from htp_reproduction.common import load_upstream
from htp_reproduction import stage2_encoder as fast
import stage2_loop_reference as ref

load_upstream()
from model.unet import Encoder, TransformerSA


def ragged_points():
    torch.manual_seed(42)
    # Strided storage, arbitrary invalid IDs/NaNs, singleton and long blocks.
    x = torch.randn(3, 40, 4)[:, :, ::2]
    lens = torch.tensor([1, 17, 12])
    ids = torch.full((3, 40), -99, dtype=torch.long)
    for i, sizes in enumerate([[1], [2, 3, 12], [6, 6]]):
        ids[i, :lens[i]] = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
        x[i, lens[i]:] = float('nan')
    return x, lens, ids


def test_vector_pack_values_metadata_and_input_gradient_exact():
    x, lens, ids = ragged_points()
    x1, x2 = x.detach().requires_grad_(), x.detach().clone().requires_grad_()
    a, b = fast._pack(x1, lens, ids), ref._pack(x2, lens, ids)
    for actual, expected in zip(a, b, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    weights = torch.randn_like(a[0])
    g1 = torch.autograd.grad((a[0] * weights).sum(), x1)[0]
    g2 = torch.autograd.grad((b[0] * weights).sum(), x2)[0]
    torch.testing.assert_close(g1, g2, atol=0, rtol=0)
    assert torch.isfinite(g1).all()


def test_autocast_norm_promotion_matches_legacy_slice_copy():
    torch.manual_seed(42)
    layer = TransformerSA(64, 2, 0.).eval()
    other = copy.deepcopy(layer)
    # CPU norms can retain BF16; explicitly exercise CUDA's FP32 promotion.
    handles = [norm.register_forward_hook(lambda module, args, out: out.float())
               for obj in (layer, other) for norm in (obj.norm1, obj.norm2)]
    x = torch.randn(3, 64, 9, dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    lengths, owners, slots = torch.tensor([1, 9, 3]), torch.tensor([0, 0, 1]), torch.tensor([0, 1, 0])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        a = fast._causal_attention(layer, x, lengths, owners, slots)
        b = ref._causal_attention(other, y, lengths, owners, slots)
    assert a.dtype == b.dtype == torch.bfloat16
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    a.float().sum().backward(); b.float().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
    for handle in handles: handle.remove()


@pytest.mark.parametrize('dropout', [0., .1])
def test_attention_values_all_parameter_gradients_and_reused_layout(dropout):
    torch.manual_seed(42)
    layer = TransformerSA(64, 2, dropout).train()
    other = copy.deepcopy(layer)
    lengths = torch.tensor([1, 7, 13, 3, 2, 9, 4])
    owners = torch.tensor([0, 0, 0, 1, 2, 2, 2])
    slots = torch.tensor([0, 1, 2, 0, 0, 1, 2])
    x = torch.randn(7, 64, 13, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    layout = fast._attention_layout(lengths, owners, slots, 13)
    torch.manual_seed(812)
    a = fast._causal_attention(layer, x, lengths, owners, slots, layout)
    torch.manual_seed(812)
    b = ref._causal_attention(other, y, lengths, owners, slots)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    weights = torch.randn_like(a)
    (a * weights).sum().backward(); (b * weights).sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
    for p, q in zip(layer.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
    # A prebuilt layout can be reused on different features at this resolution.
    torch.manual_seed(123)
    cached = fast._causal_attention(layer, x * 2, lengths, owners, slots, layout)
    torch.manual_seed(123)
    rebuilt = fast._causal_attention(layer, x * 2, lengths, owners, slots)
    torch.testing.assert_close(cached, rebuilt, atol=0, rtol=0)


@pytest.mark.parametrize('dropout', [0., .1])
def test_full_original_size_encoder_forward_and_gradient_equivalence(dropout):
    torch.manual_seed(42)
    model = Encoder(ch=64, ch_multi=[1, 2, 2, 4], num_res_blocks=2, dropout=dropout).train()
    other = copy.deepcopy(model)
    x, lens, ids = ragged_points()
    x = x.detach().requires_grad_(); y = x.detach().clone().requires_grad_()
    torch.manual_seed(812)
    a = fast.encode_blocks(model, x, lens, ids)
    torch.manual_seed(812)
    b = ref.encode_blocks(other, y, lens, ids)
    for name in ['pooled', 'local_latents', 'latent_lengths', 'owners', 'slots', 'point_starts', 'point_lengths']:
        torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=0, rtol=0)
    for u, v in zip(a.length_bits, b.length_bits, strict=True):
        assert torch.equal(u, v)
    weights = torch.randn_like(a.pooled)
    (a.pooled * weights).sum().backward(); (b.pooled * weights).sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5)
    for (n, p), (_, q) in zip(model.named_parameters(), other.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5, msg=n)
    assert torch.isfinite(x.grad).all()
