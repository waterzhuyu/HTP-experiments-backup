"""Shared E3 vocabulary, strict serializers and explicit assistant loss boundary.

No model weights, raw GPS, training launcher or placeholder corpus is created.
All E3 variants add the same ordered vocabulary, preserving original token IDs.
"""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import torch
from transformers import AutoTokenizer

from .stage2_codec import PREFIXES,SIZES


SYSTEM = 'You are a professional spatial-temporal expert. Complete the requested trajectory task using the trained token representation.'
OFFICIAL_REQUEST = 'Please generate a sampling type and a travel pattern sequence of this trip.'
ROUTE_REQUEST = 'Generate the trajectory tokens for this trip using the trained representation.'
FAILURE_INPUT = '<match_failed>'
THINK = '<think>\n\n</think>\n\n'


def integer(value):
    return not isinstance(value,(bool,np.bool_)) and isinstance(value,(int,np.integer))


def shared_special_tokens(num_roads):
    if not integer(num_roads) or num_roads<1:raise ValueError('Positive static road vocabulary required')
    # First N entries exactly match official stage2_main.get_special_tokens.
    tokens=['<|t_begin|>','<|t_end|>','<|p_begin|>','<|p_end|>']
    tokens += [f'<t_{i}>' for i in range(8)]
    tokens += [f'<{p}_{i}>' for p,n in zip(PREFIXES,SIZES,strict=True) for i in range(n)]
    tokens += [f'<road_{i}>' for i in range(num_roads)]
    tokens += ['<traj>','<seg>','<empty>','<end>']
    tokens += [f'<n_{i}>' for i in range(1,9)]+[f'<dur_{i}>' for i in range(16)]
    tokens += [FAILURE_INPUT]
    if len(tokens)!=len(set(tokens)):raise ValueError('Duplicate representation vocabulary')
    return tokens


def build_shared_tokenizer(base_path,num_roads):
    tokenizer=AutoTokenizer.from_pretrained(Path(base_path),local_files_only=True,trust_remote_code=False)
    tokenizer.pad_token=tokenizer.eos_token
    before=len(tokenizer);tokens=shared_special_tokens(num_roads)
    if tokenizer.add_special_tokens({'additional_special_tokens':tokens})!=len(tokens):
        raise ValueError('Expected a fresh base tokenizer without trajectory vocabulary')
    ids=tokenizer.convert_tokens_to_ids(tokens)
    if ids!=list(range(before,before+len(tokens))):raise ValueError('Added token order/IDs differ')
    single=tokenizer(tokens,add_special_tokens=False)['input_ids']
    pairs=tokenizer([t+t for t in tokens],add_special_tokens=False)['input_ids']
    if single!=[[i] for i in ids] or pairs!=[[i,i] for i in ids]:
        raise ValueError('Trajectory symbols must each be atomic alone and concatenated')
    return tokenizer,dict(base_size=before,added_token_count=len(tokens),vocabulary_size=len(tokenizer),
        legacy_added_tokens=492+num_roads,shared_extension_tokens=29,
        first_added_id=before,last_added_id=len(tokenizer)-1,all_symbols_atomic=True,
        added_tokens=tokens,added_ids=ids)


def validate_codes(codes):
    a=np.asarray(codes)
    if (a.ndim!=2 or a.shape[1]!=4 or not len(a) or a.dtype.kind not in 'iu'
            or np.any(a<0) or np.any(a>=np.array(SIZES))):
        raise ValueError('Valid nonempty four-layer RQ codes required')
    return a


def length_bits(point_count):
    if not integer(point_count) or point_count<1:raise ValueError('Positive observed point count required')
    n=int(point_count);bits=[]
    for _ in range(3):bits.append(n%2);n=(n+1)//2
    return bits


def legacy_answer(codes,bits):
    codes=validate_codes(codes);bits=list(bits)
    if len(bits)!=3 or any(not integer(b) or b not in (0,1) for b in bits):
        raise ValueError('Three integer stride2 parity bits required')
    category=sum(int(b)<<(2-i) for i,b in enumerate(bits))
    units=['<|p_begin|>'+''.join(f'<{p}_{int(v)}>' for p,v in zip(PREFIXES,row,strict=True))+'<|p_end|>' for row in codes]
    return f'<t_{category}>, <|t_begin|>'+', '.join(units)+'<|t_end|>'


def legacy_from_record(record):
    # Validate the existing official token pickle rather than trusting text fields.
    match=re.fullmatch(r'<t_([0-7])>',record['len_type_token'])
    if match is None:raise ValueError('Invalid official length type')
    category=int(match[1]);codes=[]
    for row in record['latent_token']:
        if len(row)!=4:raise ValueError('Incomplete official RQ tuple')
        values=[]
        for p,token in zip(PREFIXES,row,strict=True):
            m=re.fullmatch(r'<'+p+r'_(0|[1-9][0-9]*)>',token)
            if m is None:raise ValueError('Invalid official code spelling')
            values.append(int(m[1]))
        codes.append(values)
    return legacy_answer(codes,[(category>>j)&1 for j in (2,1,0)])


def road_sequence(roads,num_roads):
    ids=list(roads)
    if not ids or any(not integer(r) or not 0<=r<num_roads for r in ids):
        raise ValueError('Nonempty original road IDs required')
    return ''.join(f'<road_{int(r)}>' for r in ids)


def given_route_prompt(official_description):
    """Keep every common official condition; change only the final task request."""
    if not isinstance(official_description,str) or not official_description.endswith(OFFICIAL_REQUEST):
        raise ValueError('Verified official given-route description required')
    return official_description[:-len(OFFICIAL_REQUEST)]+ROUTE_REQUEST


def observed_prefix_text(encoded,*,variant,num_roads):
    if variant not in {'E3-a','E3-b','E3-c'} or encoded.get('view')!='prefix80':
        raise ValueError('Encoded prefix80 input required')
    if encoded.get('status')=='missing_match_input':
        if (encoded.get('input_text')!=FAILURE_INPUT or encoded.get('codes') is not None
                or encoded.get('route') is not None):raise ValueError('Invalid common missing-match input')
        return FAILURE_INPUT
    if encoded.get('status')!='encoded':raise ValueError('Unfinished/invalid prefix encoding')
    if variant=='E3-a':
        return road_sequence(encoded['route'],num_roads)+'\n'+legacy_answer(encoded['codes'],encoded['length_bits'])
    from .stage2_codec import parse_segments
    text=encoded['input_text']
    segments=parse_segments(text,variant=variant,num_roads=num_roads,given_route=encoded['route'])
    recovered=[list(unit.code) for seg in segments for unit in seg.units]
    if recovered!=encoded['codes']:raise ValueError('Prefix text differs from its actual re-encoded codes')
    return text


def destination_prompt(encoded,*,variant,num_roads):
    text=observed_prefix_text(encoded,variant=variant,num_roads=num_roads)
    return 'Predict the destination road from the observed trajectory prefix.\nObserved trajectory: '+text+'\nOutput one road token.'


def destination_answer(road_id,num_roads):
    return road_sequence([road_id],num_roads)


def assistant_prefix(prompt):
    if not isinstance(prompt,str) or not prompt:raise ValueError('Nonempty task prompt required')
    return f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{THINK}'


def prepare_example(tokenizer,prompt,answer,*,max_context):
    """Mask by the constructed boundary, never by searching user text markers."""
    if not integer(max_context) or max_context<1 or not isinstance(answer,str) or not answer:
        raise ValueError('Nonempty answer and explicit positive context capacity required')
    prefix=assistant_prefix(prompt)
    pre=tokenizer.encode(prefix,add_special_tokens=True)
    target=tokenizer.encode(answer+'<|im_end|>',add_special_tokens=False)
    whole=tokenizer.encode(prefix+answer+'<|im_end|>',add_special_tokens=True)
    if whole!=pre+target:raise ValueError('BPE boundary merges across assistant prefix and answer')
    if len(whole)>max_context:raise ValueError('Context exceeds declared capacity; no truncation or sample drop')
    return dict(input_ids=whole,attention_mask=[1]*len(whole),labels=[-100]*len(pre)+target)


@dataclass
class TaskCollator:
    pad_token_id: int

    def __call__(self,examples):
        if not integer(self.pad_token_id) or self.pad_token_id<0:raise ValueError('Nonnegative pad token ID required')
        if not examples:raise ValueError('Empty SFT batch')
        maximum=max(len(e['input_ids']) for e in examples);ids=[];masks=[];labels=[]
        for e in examples:
            n=len(e['input_ids'])
            if n!=len(e['attention_mask']) or n!=len(e['labels']) or not n or e['attention_mask']!=[1]*n:
                raise ValueError('Unpadded explicit-boundary task example required')
            if any(not integer(v) or v<0 for v in e['input_ids']):raise ValueError('Nonnegative integer input token IDs required')
            supervised=[i for i,v in enumerate(e['labels']) if v!=-100]
            if (not supervised or supervised!=list(range(supervised[0],n))
                    or any(e['labels'][i]!=e['input_ids'][i] for i in supervised)):
                raise ValueError('A contiguous actual assistant answer must be supervised')
            pad=maximum-n;ids.append(e['input_ids']+[self.pad_token_id]*pad)
            masks.append(e['attention_mask']+[0]*pad);labels.append(e['labels']+[-100]*pad)
        return {k:torch.tensor(v,dtype=torch.long) for k,v in [('input_ids',ids),('attention_mask',masks),('labels',labels)]}
