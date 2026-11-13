import numpy as np
import pandas as pd
import pytest
from htp_reproduction.corpus import official_prompts_chunked, make_token, get_parquet


@pytest.mark.parametrize('city',['chengdu','porto'])
def test_chunked_conversion_is_exact_official_prompt_and_order(city):
    raw=pd.DataFrame([dict(traj_id=i,user_id=i+10,time=np.array([1700000000+i,1700000030+i]),
                          cpath=np.array([0,1])) for i in range(3)])
    roads=pd.DataFrame(dict(road_name=['["Main Street", "Another Name"]','Unnamed road'],length=[100.,200.]))
    latent=[dict(traj_id=i,len_type=[int(x) for x in format(i,'03b')],
                 latent_code=np.array([[1,2,3,4],[3,4,5,6]]),road_seq=[0,1]) for i in [2,0,1]]
    tokens=make_token(latent,256,[8,4,2,1],[1,2,2,4])
    direct=get_parquet(tokens,roads,raw,city)
    chunked=official_prompts_chunked(tokens,roads,raw,city,chunk_size=1)
    pd.testing.assert_frame_equal(chunked,direct)
    assert chunked.traj_id.tolist()==[2,0,1]
    assert '<a_1><b_2><c_3><d_4>' in chunked.answer.iloc[0]
    assert '<road_0><road_1>' in chunked.desc.iloc[0]
    assert '<road_' not in chunked.answer.iloc[0]


def test_all_length_bits_serialize_without_collapsing_tuple_levels():
    latent=[dict(traj_id=i,len_type=[int(x) for x in format(i,'03b')],
                 latent_code=np.array([[31,63,127,255]]),road_seq=[0]) for i in range(8)]
    tokens=make_token(latent,256,[8,4,2,1],[1,2,2,4])
    assert [r['len_type_token'] for r in tokens]==[f'<t_{i}>' for i in range(8)]
    assert tokens[0]['latent_token']==[['<a_31>','<b_63>','<c_127>','<d_255>']]
