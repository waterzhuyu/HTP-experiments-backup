import pyarrow.parquet as pq
import pytest

from htp_reproduction.stage2_generation_decode import EmittedDecoder
from htp_reproduction.stage2_text import legacy_answer
from htp_reproduction.stage4_pilot10_g_score_run import decode_given_path, decode_od_path, write_decoded
from test_stage2_codec import decoder


def test_generation_paths_keep_route_provenance_and_capped_requests(decoder, tmp_path):
    model, roads, mbr, norm = decoder
    model.eval().requires_grad_(False)
    frozen = EmittedDecoder(model.backbone, roads, mbr, norm, variant='E3-a', city='chengdu')
    opts = dict(city='chengdu', variant='E3-a', num_roads=len(roads))
    rhythm = legacy_answer([[1, 2, 3, 4]], [0, 0, 0])
    common = dict(traj_id=7, match_status='full_native', prefix_tokens=81)
    public = dict(common, prompt='Here is a summary of the user\'s travel information: '
                                 'The road sequence is <road_0><road_1>, mainly passing through local roads.')
    raw = dict(common, answer_text=rhythm, stopped_on_eos=True, hit_generation_cap=False, generated_tokens=25)
    given = decode_given_path([raw], [public], frozen, **opts)
    assert given[0]['status'] == 'decoded'
    assert len(given[0]['gps_traj']) == 8
    with pytest.raises(ValueError, match='observed public route'):
        decode_given_path([raw], [dict(public, traj_id=9)], frozen, **opts)
    actual_od = dict(raw, answer_text='<traj><road_1><road_2><end>\n' + rhythm)
    capped = dict(raw, traj_id=12, answer_text='', stopped_on_eos=False, hit_generation_cap=True)
    inputs, od = decode_od_path([actual_od, capped], frozen, **opts)
    assert 'given_route' not in inputs[0]
    assert od[0]['status'] == 'decoded' and od[0]['emitted_route'] == [1, 2]
    assert od[1]['status'] == 'invalid_generation' and od[1]['emitted_route'] is None
    written = write_decoded(tmp_path, 'origin_destination', od)
    assert written['statuses'] == {'decoded': 1, 'invalid_generation': 1}
    table = pq.read_table(written['shards'][0]['path'])
    assert table['traj_id'].to_pylist() == [7, 12]
    assert table['emitted_route'].to_pylist() == [[1, 2], None]
