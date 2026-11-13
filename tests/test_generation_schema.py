import pytest
from htp_reproduction.generation_schema import parse_and_validate, generated_token_count


def text(bits='7',pattern='<a_31><b_63><c_127><d_255>'):
    return '<road_1><road_2> prompt <t_'+bits+'>, <|t_begin|><|p_begin|>'+pattern+'<|p_end|><|t_end|>'


def test_upstream_prompt_roads_and_full_tuple_are_preserved():
    row=parse_and_validate(text(),3)
    assert row['generated_road_seq']==[1,2]
    assert row['pattern_list']==[[31,63,127,255]]
    assert row['decoded_point_count']==1
    assert parse_and_validate(text('0'),3)['decoded_point_count']==8
    # Preserve upstream behavior if a model unexpectedly emits another road.
    assert parse_and_validate(text()+'<road_0>',3)['generated_road_seq']==[1,2,0]


@pytest.mark.parametrize('bad',[text(pattern='<a_32><b_0><c_0><d_0>'),
    '<road_1><t_0>',text(pattern='<a_0>'),text().replace('<t_7>','')])
def test_invalid_output_is_not_silently_repaired(bad):
    with pytest.raises((ValueError,IndexError,KeyError)):parse_and_validate(bad,3)


def test_eos_count_excludes_batch_padding_after_first_stop():
    assert generated_token_count([4,5,9,0,0],[9,0])==3
    assert generated_token_count([4,5,6],[9,0])==3
