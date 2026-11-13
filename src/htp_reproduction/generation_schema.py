"""Keep upstream parsing for valid outputs; classify malformed ones explicitly."""
import ast
import numpy as np
from .common import load_upstream

load_upstream()
from stage3_pattern_generation import extract_response


def parse_and_validate(text, num_roads, sizes=(32,64,128,256)):
    patterns, sampling, roads=extract_response(text)
    bits=ast.literal_eval(sampling)
    if len(bits)!=3 or any(type(x) is not int or x not in [0,1] for x in bits):
        raise ValueError('invalid_length_bits')
    codes=np.asarray(patterns,dtype=np.int64)
    if codes.ndim!=2 or codes.shape[1]!=4 or codes.shape[0]<1:
        raise ValueError('missing_or_invalid_pattern_tuple')
    if np.any(codes<0) or np.any(codes>=np.asarray(sizes)[None]):
        raise ValueError('pattern_id_out_of_range')
    if not roads or len(roads)>512 or min(roads)<0 or max(roads)>=num_roads:
        raise ValueError('invalid_given_or_emitted_road_sequence')
    points=len(codes)
    for bit in reversed(bits):points=2*points-bit
    if points<1:raise ValueError('nonpositive_generated_length')
    return dict(pattern_list=patterns,sampling_type=str(bits),generated_road_seq=roads,
                decoded_point_count=points)


def generated_token_count(ids, eos_ids):
    eos=set(eos_ids if isinstance(eos_ids,list) else [eos_ids])
    for i,value in enumerate(ids):
        if value in eos:return i+1
    return len(ids)
