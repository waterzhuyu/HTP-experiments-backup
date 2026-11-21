import pytest

from htp_reproduction.stage2_generation_decode import InvalidGeneration
from htp_reproduction.stage2_text import legacy_answer
from htp_reproduction.stage4_pilot10_od_contract import emitted_input, prompt, route_outcomes, supervised_row


def test_prompt_contains_only_permitted_endpoint_symbols_and_departure():
    p=prompt('chengdu',1,3,3601,False,10)
    assert '<road_1>' in p and '<road_3>' in p and '<road_2>' not in p
    assert '01:00:01 local time, weekday' in p
    assert 'cadence: 10 seconds' in p


def make_legacy(route, rhythm, trip=1):
    return dict(traj_id=trip, stopped_on_eos=True, hit_generation_cap=False,
                answer_text='<traj>'+''.join(f'<road_{x}>' for x in route)+'<end>\n'+rhythm)


def test_legacy_has_full_emitted_route_and_generated_parity_only():
    r=dict(traj_id=1, view='full_native', status='encoded', selected_points=8, selected_input_sha256='a'*64,
        route=[1,2,3], length_bits=[0,0,0], codes=[[0,0,0,0]], block_counts=None, block_duration_s=None)
    r['input_text']=legacy_answer(r['codes'],r['length_bits'])
    pair=supervised_row('porto',(1,1,3,354,True),r,variant='E3-a',num_roads=10)
    assert '<road_2>' not in pair['prompt'] and '<road_2>' in pair['answer']
    pred=make_legacy(r['route'],r['input_text'])
    model_input=emitted_input(pred,city='porto',variant='E3-a',num_roads=10)
    assert model_input['given_route']==[1,2,3]
    with pytest.raises(ValueError,match='termination'):
        emitted_input(dict(pred,truth_route=[1,3]),city='porto',variant='E3-a',num_roads=10)


def test_all_requested_rows_keep_cap_and_illegal_routes():
    rhythm=legacy_answer([[0,0,0,0]],[0,0,0])
    rows=[make_legacy([1,2,3],rhythm),make_legacy([1,3],rhythm,2),
          dict(traj_id=3,answer_text='',stopped_on_eos=False,hit_generation_cap=True)]
    q=route_outcomes(rows,[1,2,3],[1,1,1],[3,3,3],[set(),{2},{3},set()],city='chengdu',variant='E3-a')
    assert q['total']==3 and q['counts']['directed_legal_route']==1
    assert q['counts']['destination_road_reached']==2 and q['failures']=={'generation_cap_without_eos':1}


def test_interleaved_uses_emitted_route_without_endpoint_repair():
    text='<traj><seg><road_2><a_0><b_0><c_0><d_0><dur_1><seg><road_3><empty><end>'
    row=dict(traj_id=1, answer_text=text,stopped_on_eos=True,hit_generation_cap=False)
    assert emitted_input(row,city='chengdu',variant='E3-c',num_roads=10)['given_route']==[2,3]
    with pytest.raises(InvalidGeneration):
        emitted_input(dict(row,answer_text=text[:-5]),city='chengdu',variant='E3-c',num_roads=10)
