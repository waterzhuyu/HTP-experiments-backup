import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from htp_reproduction.stage3_e2_pilot10_content import decode_factors, read_routes


def test_content_reads_complete_route_not_repeated_point_labels(tmp_path):
    p = tmp_path / 'trips.parquet'
    pq.write_table(pa.table({'traj_id': [3, 11], 'cpath': [[2, 8, 9], [4, 5]],
                             'opath': [[2, 2, 9], [4, 4, 5]]}), p, row_group_size=1)
    ids = dict(train=dict(raw_rows=np.array([0]), traj_ids=np.array([3])),
               validation=dict(raw_rows=np.array([1]), traj_ids=np.array([11])))
    assert read_routes(p, ids, 10) == {'train': {3: [2, 8, 9]}, 'validation': {11: [4, 5]}}


def test_directed_factor_decoder_keeps_endpoint_and_exact_alternatives():
    factors = ['s', 'x', 'x', 'x', 't']
    groups = {'s': [0], 'x': [1, 2, 3], 't': [4]}
    scores = [0., 1., 3., 5., 0.]
    edges = [{1, 2}, {4}, {4}, {4}, set()]
    seq = ['s', 'x', 't']
    assert decode_factors(seq, factors, groups, None, 0, 4, scores) == ([0, 3, 4], 2)
    assert decode_factors(seq, factors, groups, edges, 0, 4, scores) == ([0, 2, 4], 2)
    assert decode_factors(seq, factors, groups, edges, 0, 4, [0.] * 5) == ([0, 1, 4], 2)
    assert decode_factors(seq, factors, groups, edges, 4, 0, scores) == (None, 0)
