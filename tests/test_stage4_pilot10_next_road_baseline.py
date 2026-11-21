import numpy as np

from htp_reproduction.stage4_pilot10_next_road_baseline import predict


def test_local_counts_global_backoff_restricted_support_and_missing_prefix():
    next_roads = [{2}, set(), {1}, {0}, {1, 3}, {2}]
    train_last = np.array([0,0,0,1,1,2,-1,4])
    train_y = np.array([1,1,2,3,3,3,2,-1])
    unrestricted, graph = predict(train_last, train_y, np.array([0,1,-1,5]), next_roads)
    np.testing.assert_array_equal(unrestricted[:,0],[1,3,3,3])
    np.testing.assert_array_equal(graph[:,0],[2,-1,3,2])
    assert len(np.unique(unrestricted[0])) == 5
