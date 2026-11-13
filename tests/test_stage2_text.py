import ast
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from htp_reproduction.common import UPSTREAM
from htp_reproduction.stage2_codec import blocks_to_segments,serialize_segments
from htp_reproduction.stage2_segments import road_blocks
from htp_reproduction.stage2_text import (FAILURE_INPUT,OFFICIAL_REQUEST,THINK,TaskCollator,
    assistant_prefix,build_shared_tokenizer,destination_answer,destination_prompt,
    given_route_prompt,legacy_answer,legacy_from_record,length_bits,prepare_example,shared_special_tokens)
from htp_reproduction.stage2_token_budget import placeholder_interleaving


@pytest.fixture(scope='module')
def tokenizer():
    base=Path('/workspace/guozuyu/htp_models/Qwen3-1.7B')
    assert base.is_dir(), 'Run the integration test in the authoritative frozen remote workspace'
    return build_shared_tokenizer(base,3)[0]


def test_shared_vocabulary_preserves_exact_official_order_for_both_cities():
    # Execute only the official pure function; do not import its training launcher.
    tree=ast.parse((UPSTREAM/'stage2_main.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_special_tokens')
    namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<official-vocab>','exec'),namespace)
    for city in ['chengdu','porto']:
        cfg=yaml.safe_load((UPSTREAM/f'config/{city}/stage1_config.yaml').read_text())
        # Upstream injects this static network count at runtime, not in YAML.
        cfg['num_roads']={'chengdu':39503,'porto':10537}[city]
        original=namespace['get_special_tokens'](cfg);shared=shared_special_tokens(cfg['num_roads'])
        assert shared[:len(original)]==original
        assert len(shared)==len(original)+29 and shared[-1]==FAILURE_INPUT


@pytest.mark.parametrize('n',list(range(1,18)))
def test_legacy_serializer_exact_official_punctuation_and_stride_parity(n):
    codes=np.tile([31,63,127,255],((n+7)//8,1))
    bits=length_bits(n);category=4*(n%2)+2*(((n+1)//2)%2)+(((n+3)//4)%2)
    unit='<|p_begin|><a_31><b_63><c_127><d_255><|p_end|>'
    expected=f'<t_{category}>, <|t_begin|>'+', '.join([unit]*len(codes))+'<|t_end|>'
    assert legacy_answer(codes,bits)==expected
    record=dict(len_type_token=f'<t_{category}>',latent_token=[['<a_31>','<b_63>','<c_127>','<d_255>']]*len(codes))
    assert legacy_from_record(record)==expected


def test_real_tokenizer_boundary_is_not_first_think_in_user_text(tokenizer):
    prompt='A road name contains '+THINK+' and extra text.';answer='<road_2>'
    e=prepare_example(tokenizer,prompt,answer,max_context=1000)
    prefix=tokenizer.encode(assistant_prefix(prompt),add_special_tokens=True)
    assert e['labels'][:len(prefix)]==[-100]*len(prefix)
    assert e['labels'][len(prefix):]==tokenizer.encode(answer+'<|im_end|>',add_special_tokens=False)
    assert e['input_ids']==prefix+e['labels'][len(prefix):]
    with pytest.raises(ValueError,match='no truncation'):
        prepare_example(tokenizer,prompt,answer,max_context=len(e['input_ids'])-1)


def test_collator_masks_all_user_text_and_only_padding_but_preserves_answer_eos(tokenizer):
    a=prepare_example(tokenizer,'long prompt '*20,'<road_0>',max_context=1000)
    b=prepare_example(tokenizer,'short','<road_1>',max_context=1000)
    before=deepcopy([a,b]);batch=TaskCollator(tokenizer.pad_token_id)([a,b]);n=len(b['input_ids'])
    assert [a,b]==before
    assert batch['attention_mask'][1,n:].eq(0).all()
    assert batch['labels'][1,n:].eq(-100).all()
    assert batch['input_ids'][1,n:].eq(tokenizer.eos_token_id).all()
    assert batch['labels'][1,n-1].item()==tokenizer.eos_token_id
    bad=deepcopy(b);bad['labels'][1]=bad['input_ids'][1]
    with pytest.raises(ValueError,match='contiguous'):TaskCollator(tokenizer.pad_token_id)([bad])


def test_given_route_conditions_preserved_but_destination_excludes_labels():
    condition='Roads <road_0><road_1>, start 09:00, desired duration 30 sec. '
    assert given_route_prompt(condition+OFFICIAL_REQUEST).startswith(condition)
    encoded=dict(view='prefix80',status='encoded',route=[0,1],codes=[[1,2,3,4]],length_bits=[0,0,0])
    before=destination_prompt(encoded,variant='E3-a',num_roads=3)
    encoded.update(destination_label=2,full_route=[2],suffix_gps=[[90,90]],full_duration=900)
    assert destination_prompt(encoded,variant='E3-a',num_roads=3)==before
    assert '<road_2>' not in before and '900' not in before
    assert destination_answer(2,3)=='<road_2>'


def test_failed_matching_retains_identical_common_input_across_variants():
    encoded=dict(view='prefix80',status='missing_match_input',input_text=FAILURE_INPUT,codes=None,route=None)
    prompts=[destination_prompt(encoded,variant=v,num_roads=3) for v in ['E3-a','E3-b','E3-c']]
    assert len(set(prompts))==1 and FAILURE_INPUT in prompts[0]
    encoded['codes']=[[1,2,3,4]]
    with pytest.raises(ValueError):destination_prompt(encoded,variant='E3-a',num_roads=3)


@pytest.mark.parametrize('variant',['E3-b','E3-c'])
def test_actual_token_cost_independent_of_code_values_and_empty_road_preservation(tokenizer,variant):
    record=dict(path=[0,1,0,2],time_seq=np.arange(14)*15);occurrence=[0]*11+[2]*3
    placeholder,symbols,count,empty=placeholder_interleaving(record,occurrence,variant,3)
    blocks=road_blocks(record['path'],occurrence,record['time_seq'],variant=variant)
    real=serialize_segments(blocks_to_segments(blocks,np.tile([31,63,127,255],(count,1)),
        variant=variant,num_roads=3),variant=variant,num_roads=3)
    assert placeholder!=real and empty==2 and count==(3 if variant=='E3-b' else 2)
    assert placeholder.count('<seg>')==4 and placeholder.count('<empty>')==2
    assert len(tokenizer.encode(placeholder+'<|im_end|>',add_special_tokens=False))==symbols+1
    assert len(tokenizer.encode(real+'<|im_end|>',add_special_tokens=False))==symbols+1
    encoded=dict(view='prefix80',status='encoded',route=[0,1,0,2],codes=[[31,63,127,255]]*count,input_text=real)
    prompt=destination_prompt(encoded,variant=variant,num_roads=3)
    assert real in prompt
    encoded['codes'][0]=[0,0,0,0]
    with pytest.raises(ValueError,match='actual re-encoded'):destination_prompt(encoded,variant=variant,num_roads=3)
