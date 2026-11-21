import numpy as np

from htp_reproduction.stage3_e2_pilot10_od_routes import cost_matrix, predict_routes, route_scores, transitions


def test_target_road_ids_do_not_affect_transferred_factor_counts():
    source = ['source-only', 'preferred', 'disfavoured', 'end']
    counts = transitions([[0, 1, 3]] * 8, source)
    target = ['source-only', 'disfavoured', 'end', 'preferred']
    graph = [{1, 3}, {2}, set(), {2}]
    lengths = np.array([2., 2., 2., 7.])
    assert predict_routes(cost_matrix(graph, lengths), [(0, 2)]) == {(0, 2): [0, 1, 2]}
    assert predict_routes(cost_matrix(graph, lengths, target, counts), [(0, 2)]) == {(0, 2): [0, 3, 2]}


def test_public_od_respects_direction_and_equal_endpoints():
    # Equal intermediate lengths make this graph test independent of which legal tied path is chosen.
    graph = [{1}, {2}, set()]
    matrix = cost_matrix(graph, np.ones(3))
    outs = predict_routes(matrix, [(0, 2), (2, 0), (1, 1)])
    assert outs == {(0, 2): [0, 1, 2], (1, 1): [1], (2, 0): None}


def test_unequal_routes_use_multisets_and_never_truncate():
    actual = route_scores([0, 1, 0, 2], [0, 2], np.ones(3))
    assert actual == dict(reached=1, exact=0, road_f1=2/3, transition_f1=1/2, hop_mae=2, metres_mae=2.)
    assert route_scores([0, 1], None, np.ones(2))['road_f1'] == 0.
