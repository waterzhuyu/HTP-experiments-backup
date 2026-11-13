import numpy as np
import pytest

from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage2_matching import (
    LocalFrame, MatchConfig, network_features, parse_result, route_occurrences,
    write_selected_views,
)


def test_frame_roundtrip_and_units():
    frame = LocalFrame(104., 30.)
    points = np.array([[104., 30.], [104.001, 30.001]])
    xy = frame.project(points)
    np.testing.assert_allclose(xy[1], [96.29776426, 111.19508023])
    np.testing.assert_allclose(frame.inverse(xy), points, rtol=0, atol=1e-12)
    with pytest.raises(ValueError): frame.project([[181., 30.]])


def test_topology_exact_including_self_loop_and_isolated_road():
    lines = [np.array([[0.,0.],[.001,0.]]), np.array([[.001,0.],[.002,0.]]),
             np.array([[.002,0.],[.003,0.],[.002,0.]]), np.array([[1.,1.],[1.001,1.]])]
    graph = np.array([[0,1],[1,2],[2,2]])
    features, lengths, audit = network_features(lines, graph, LocalFrame(0.,0.))
    assert [x['properties']['id'] for x in features] == [1,2,3,4]
    assert features[0]['properties']['target'] == features[1]['properties']['source']
    assert audit['topology_exact'] and audit['adjacency_pairs'] == 3
    assert (lengths > 0).all()
    with pytest.raises(ValueError, match='topology'):
        network_features(lines, graph[:2], LocalFrame(0.,0.))


def test_transition_paths_disambiguate_unobserved_loop():
    # Both observations occupy road 0, separated by an unobserved loop.
    route = np.array([0,1,2,0])
    np.testing.assert_array_equal(route_occurrences(route, [0,0], '1,2,3,1', 3), [0,3])
    with pytest.raises(ValueError, match='expansion'):
        route_occurrences(route, [0,0], '1', 3)
    with pytest.raises(ValueError, match='disagrees'):
        route_occurrences(route, [0,0], '1,3,2,1', 3)
    np.testing.assert_array_equal(route_occurrences([0], [0], '', 1), [0])


def fixture():
    frame = LocalFrame(0.,0.)
    xy = np.array([[10.,1.],[20.,2.],[30.,3.]])
    view = make_gps_view(77, frame.inverse(xy), [0.,10.,20.], view='prefix80')
    network = dict(frame=frame, lengths=np.array([100.]), adjacency=set())
    row = dict(id='4', opath='1,1', cpath='1', duration='10', tpath='1',
               error='1,2', offset='10,20', length='100,100', pgeom='LINESTRING (10 0,20 0)')
    return view, network, row


def test_parser_exact_identity_projection_and_occurrence():
    view, network, row = fixture()
    result = parse_result(row, view, 4, network, MatchConfig())
    assert result['status'] == 'matched' and result['traj_id'] == 77
    assert result['opath'] == [0,0] and result['occurrence'] == [0,0]
    for field, value in [('id','5'), ('duration','20'), ('length','101,100'),
                         ('opath','0,1'), ('pgeom','LINESTRING (10 3,20 0)')]:
        with pytest.raises((ValueError, AssertionError)):
            parse_result(dict(row, **{field:value}), view, 4, network, MatchConfig())


def test_no_candidate_failure_retained_by_order():
    view, network, row = fixture()
    row.update({key:'' for key in ['opath','cpath','tpath','error','offset','length','pgeom']})
    row['id'] = '0'
    result = parse_result(row, view, 4, network, MatchConfig())
    assert result['status'] == 'unmatched_no_candidate'
    assert result['traj_id'] == 77 and result['engine_id_recovered_by_order']
    with pytest.raises(ValueError):
        parse_result(dict(row, id='9'), view, 4, network, MatchConfig())
    with pytest.raises(ValueError):
        parse_result(dict(row, offset='10'), view, 4, network, MatchConfig())


def test_suffix_cannot_change_matcher_input(tmp_path):
    gps = np.array([[0.,0.],[.001,0.],[.002,0.],[.003,0.],[.004,0.]])
    times = np.arange(5.)
    a = make_gps_view(1, gps, times, view='prefix80')
    gps[-1] = [10.,10.]; times[-1] = 10000.
    b = make_gps_view(1, gps, times, view='prefix80')
    write_selected_views([a], LocalFrame(0.,0.), tmp_path/'a.csv')
    write_selected_views([b], LocalFrame(0.,0.), tmp_path/'b.csv')
    assert (tmp_path/'a.csv').read_bytes() == (tmp_path/'b.csv').read_bytes()
    assert a.input_sha256 == b.input_sha256
    with pytest.raises(ValueError):
        write_selected_views([a,b], LocalFrame(0.,0.), tmp_path/'bad.csv')


@pytest.mark.parametrize('kwargs', [{'candidates':True}, {'candidates':0}, {'vmax_mps':0}, {'radius_m':float('nan')}])
def test_config_rejects_invalid_physical_parameters(kwargs):
    with pytest.raises(ValueError): MatchConfig(**kwargs)
