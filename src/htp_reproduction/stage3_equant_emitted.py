"""Give the matched 512-entry quantizers one atomic token per rhythm support."""

from copy import deepcopy
import re

import numpy as np
import torch
from torch import nn

from .stage2_codec import blocks_to_segments, serialize_segments
from .stage2_generation_decode import EmittedDecoder, InvalidGeneration, emitted_support
from .stage2_text import build_shared_tokenizer, legacy_answer
from .stage3_equant_pilot10_train import CODE_COUNT


SINGLE_ATOM = re.compile(r'<q_(0|[1-9][0-9]*)>')
BRIDGE_TUPLE = re.compile(r'<a_([0-9]+)><b_([0-9]+)><c_0><d_0>')
OLD_ATOM = re.compile(r'<[abcd]_[^<>]*>')


def pack_ids(codes):
    values = np.asarray(codes)
    if (values.ndim != 2 or values.shape[1] != 1 or not len(values) or values.dtype.kind not in 'iu'
            or np.any((values < 0) | (values >= CODE_COUNT))):
        raise ValueError('Expected one code in 0–511 per nonempty rhythm support')
    idx = values[:, 0].astype(np.int64, copy=False)
    # 32 × 16 is a reversible transport through the existing structural parser.
    return np.stack((idx // 16, idx % 16, np.zeros_like(idx), np.zeros_like(idx)), axis=-1)


def code_answer(codes, *, variant, num_roads, length_bits=None, blocks=None):
    """Serialize the original layout with one textual code per nonempty support."""
    packed = pack_ids(codes)
    if variant == 'E3-a' and blocks is None and length_bits is not None:
        text = legacy_answer(packed, length_bits)
    elif variant in ('E3-b', 'E3-c') and blocks is not None and length_bits is None:
        segments = blocks_to_segments(blocks, packed, variant=variant, num_roads=num_roads)
        text = serialize_segments(segments, variant=variant, num_roads=num_roads)
    else:
        raise ValueError('Original parity or road-block support is required for the selected layout')
    return BRIDGE_TUPLE.sub(lambda match: f'<q_{int(match[1])*16+int(match[2])}>', text)


def bridge_answer(text):
    """Use the existing layout and duration validator with explicit ID transport."""
    if not isinstance(text, str) or len(text) > 1_000_000:
        raise InvalidGeneration('invalid_single_code_text')
    if OLD_ATOM.search(text):
        raise InvalidGeneration('residual_codes_in_single_code_answer')

    def convert(match):
        value = int(match[1])
        if value >= CODE_COUNT:
            raise InvalidGeneration('single_code_out_of_range')
        first, second = divmod(value, 16)
        return f'<a_{first}><b_{second}><c_0><d_0>'
    return SINGLE_ATOM.sub(convert, text)


def single_code_support(row, *, variant, num_roads, cadence_seconds):
    normalized = {**row, 'answer_text': bridge_answer(row['answer_text'])} if row['stopped_on_eos'] else row
    support = emitted_support(normalized, variant=variant, num_roads=num_roads, cadence_seconds=cadence_seconds)
    packed = support['codes']
    support['codes'] = (16 * packed[:, :1] + packed[:, 1:2]).astype(np.int64, copy=False)
    return support


class _SingleCodeTransport(nn.Module):
    def __init__(self, quantizer):
        super().__init__()
        self.quantizer = quantizer

    def encode(self, transport):
        if (transport.ndim != 2 or transport.shape[0] != 4 or transport.dtype != torch.long
                or torch.any((transport[0] < 0) | (transport[0] >= 32))
                or torch.any((transport[1] < 0) | (transport[1] >= 16))
                or torch.any(transport[2:] != 0)):
            raise ValueError('Invalid bridge into the trained single codebook')
        ids = 16 * transport[:1] + transport[1:2]
        return self.quantizer.encode(ids)


class SingleCodeEmittedDecoder:
    """Use published layout and GPS decoding with the trained one-column IDs."""
    def __init__(self, model, roads, mbr, normalization, *, variant, city):
        base = model if variant == 'E3-a' else model.backbone
        if list(base.rq_quant.n_embed) != [CODE_COUNT] or model.training:
            raise ValueError('An evaluated 512-entry VQ or FSQ model is required')
        if any(p.requires_grad or p.device.type != 'cpu' or p.dtype != torch.float32
               for p in model.parameters()):
            raise ValueError('A frozen FP32 CPU model is required')
        # Decoder-only clone. The actual encoder and single-codebook model remain intact.
        copied = deepcopy(model)
        copied_base = copied if variant == 'E3-a' else copied.backbone
        copied_base.rq_quant = _SingleCodeTransport(copied_base.rq_quant).eval()
        self.decoder = EmittedDecoder(copied, roads, mbr, normalization, variant=variant, city=city)

    def decode(self, row):
        normalized = {**row, 'answer_text': bridge_answer(row['answer_text'])} if row['stopped_on_eos'] else row
        return self.decoder.decode(normalized)


def build_quantizer_control_tokenizer(base_path, num_roads):
    """One common Qwen vocabulary for RQ, VQ and FSQ generation controls."""
    tokenizer, metadata = build_shared_tokenizer(base_path, num_roads)
    symbols = [f'<q_{i}>' for i in range(CODE_COUNT)]
    start = len(tokenizer)
    if tokenizer.add_special_tokens({'additional_special_tokens': symbols},
                                    replace_additional_special_tokens=False) != CODE_COUNT:
        raise ValueError('Expected 512 previously unused single-code symbols')
    ids = tokenizer.convert_tokens_to_ids(symbols)
    if (ids != list(range(start, start + CODE_COUNT))
            or tokenizer.encode(''.join(symbols), add_special_tokens=False) != ids
            or tokenizer.convert_tokens_to_ids(metadata['added_tokens']) != metadata['added_ids']):
        raise ValueError('Code atoms or existing public prompt IDs changed')
    return tokenizer, {
        **metadata, 'added_tokens': metadata['added_tokens'] + symbols,
        'added_ids': metadata['added_ids'] + ids, 'added_token_count': metadata['added_token_count'] + CODE_COUNT,
        'vocabulary_size': len(tokenizer), 'last_added_id': len(tokenizer) - 1,
        'single_codebook_tokens': symbols, 'single_codebook_token_ids': ids,
    }
