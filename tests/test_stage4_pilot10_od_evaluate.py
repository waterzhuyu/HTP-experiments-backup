import numpy as np
import pytest

from htp_reproduction.stage2_generation_decode import EmittedDecoder
from htp_reproduction.stage2_text import legacy_answer
from htp_reproduction.stage4_pilot10_od_evaluate import decode_od, score_od
from test_stage2_codec import decoder


def test_od_real_frozen_decoder_has_no_reference_route_and_keeps_failed_rows(decoder):
    model,roads,mbr,norm=decoder
    model.eval().requires_grad_(False)
    d=EmittedDecoder(model.backbone,roads,mbr,norm,variant='E3-a',city='chengdu')
    rhythm=legacy_answer([[1,2,3,4]],[0,0,0])
    raw=[
        dict(traj_id=7,answer_text='<traj><road_0><road_1><end>\n'+rhythm,
             stopped_on_eos=True,hit_generation_cap=False,generated_tokens=25),
        dict(traj_id=10,answer_text='',stopped_on_eos=False,hit_generation_cap=True,generated_tokens=25)]
    out=[decode_od(row,d,city='chengdu',variant='E3-a',num_roads=3) for row in raw]
    assert out[0]['status']=='decoded' and len(out[0]['gps_traj'])==8 and out[0]['emitted_route']==[0,1]
    assert out[1]['status']=='invalid_generation' and out[1]['emitted_route'] is None
    reference=[dict(traj_id=i,gps_traj=[[104.,30.6],[104.01,30.6]],road_traj=[0,1],timestamps_s=[0.,10.])
               for i in [7,10]]
    conditions=dict(traj_ids=np.array([7,10]),origin_road=np.array([0,0]),destination_road=np.array([1,1]))
    result=score_od(reference,out,raw,conditions,[{1},{2},set()],roads,city='chengdu',variant='E3-a')
    assert result['topology_and_road_conditions']['rates']['legal_with_both_endpoints']==.5
    assert result['gps_quality']['valid_generation_coverage']==.5
    assert result['endpoint_gps_errors']['valid_pairs']==1
    with pytest.raises(ValueError,match='emitted answer'):
        decode_od(dict(raw[0],given_route=[2]),d,city='chengdu',variant='E3-a',num_roads=3)
