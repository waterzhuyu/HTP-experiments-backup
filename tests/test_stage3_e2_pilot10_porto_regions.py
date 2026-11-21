import numpy as np
import shapely

from htp_reproduction.stage3_e2_pilot10_porto_regions import classify_roads, disjoint_routes, matched_training


def test_region_membership_requires_entire_road_and_entire_trip():
    roads = shapely.linestrings([[(-8.68, 41.), (-8.67, 41.)], [(-8.59, 41.), (-8.58, 41.)],
                                 [(-8.64, 41.), (-8.61, 41.)], [(-8.63, 41.), (-8.629, 41.)]])
    labels, boundaries = classify_roads(roads)
    assert labels.tolist() == [-1, 1, 0, 0]
    assert boundaries['west_max_lon'] < boundaries['meridian_lon'] < boundaries['east_min_lon']
    assert disjoint_routes({1:[0], 2:[1], 3:[0,2,1], 4:[1,0,1], 5:[3]}, labels) == {
        'west':{1:[0]}, 'east':{2:[1]}}


def test_matching_preserves_smaller_region_and_is_order_independent():
    west={i:[0] for i in range(10,20)}
    east={4:[2], 9:[2]}
    once=matched_training({'west':west,'east':east})
    assert once==matched_training({'west':dict(reversed(list(west.items()))),'east':east})
    assert once['east']==east and len(once['west'])==2
    assert np.all(np.diff(list(once['west']))>0)
