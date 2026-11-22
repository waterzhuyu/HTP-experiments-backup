import numpy as np
import shapely
import torch

from htp_reproduction.stage2_generation_decode import inverse_gps
from htp_reproduction.stage2_vector_check import geometry_bank
from htp_reproduction.stage3_e_detail_pilot10_e3a_features import trip_features
from test_stage2_codec import decoder


def test_e3a_features_replay_vendor_decoder_with_trip_local_road_padding(tmp_path, decoder):
    wrapper, roads, mbr, norm = decoder
    model = wrapper.backbone.eval().requires_grad_(False)
    data = tmp_path / 'rn'
    data.mkdir()
    roads.to_csv(data / 'edge_info.csv', index=False)
    bank, lengths = geometry_bank(dict(data=tmp_path, cfg={'mbr': mbr}))
    bank = torch.nn.functional.pad(bank, (0, 0, 0, 7))
    geometry = [np.asarray(shapely.from_wkt(wkt).coords) for wkt in roads.geometry]
    route = [0, 1, 0]
    occurrence = np.repeat(np.arange(3), 2)
    center = np.concatenate([geometry[road][:2] for road in route])
    delta = np.tile([.00001, .00002], (6, 1))
    export = dict(traj_id=1, route=route, codes=[[1, 2, 3, 4]],
                  length_bits=[0, 1, 0], selected_points=6)
    record = dict(traj_id=1, path=route, gps_seq=center + delta, dxy=delta,
                  time_seq=np.arange(6) * 10)
    scale = np.array([90000., 110000.])

    feature = trip_features(model, export, dict(record=record, occurrence=occurrence),
                            bank, lengths, roads, geometry, scale, norm, 10.)

    with torch.no_grad():
        geo = [bank[road, :lengths[road]] for road in route]
        percent, offset, count = model.decode(
            torch.tensor(export['codes']), torch.tensor([1]), torch.tensor([[0, 1, 0]]),
            torch.tensor([route]) + 1, torch.nn.utils.rnn.pad_sequence(geo, batch_first=True),
            lengths[route])
    # The metric reconstructs coordinates in float64 before applying meter offsets.
    baseline = inverse_gps([dict(traj_id=1, pred_percent=percent[0].numpy(),
        pred_dxy=offset[0].numpy().astype(np.float64), gen_road_seq=np.array(route), real_road_seq=[])], norm, roads)[0]

    assert int(count[0]) == len(feature['hidden']) == 6
    np.testing.assert_array_equal(feature['reset'], [True, False, True, False, True, False])
    np.testing.assert_array_equal(feature['pred_road_id'], baseline['road_traj'])
    np.testing.assert_allclose(feature['center_lonlat'] + feature['baseline_offset_m'] / scale,
                               baseline['gps_traj'], atol=1e-8, rtol=0)
