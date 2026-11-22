import numpy as np
import pytest

from htp_reproduction.stage3_e_poi_pilot10_pairs import (
    NEXT_PREFIX, NEXT_SUFFIX, augmented, observed_roads, paired_prefix,
)


def test_poi_features_repeat_only_observed_roads_and_keep_failure_input_unchanged_between_arms():
    counts = np.array([[1, 0, 0, 2, 0], [3, 1, 2, 0, 0]])
    prompt = "Here is a summary of the user's travel information: The road sequence is <road_0><road_1><road_0>, mainly passing through set."
    assert observed_roads('given_route', prompt, 2) == [0, 1, 0]
    assert augmented(prompt, [0, 1, 0], counts, 'poi').count('<poi_total_1>') == 2
    collapsed = NEXT_PREFIX + '<match_failed>' + NEXT_SUFFIX
    assert observed_roads('next_road', collapsed, 2) == []
    assert augmented(collapsed, [], counts, 'poi') == augmented(collapsed, [], counts, 'masked')


def test_pair_rejects_any_non_feature_token_drift():
    assert paired_prefix([3, 5, 6, 7], [3, 42, 61, 7], {42: 5, 61: 6}) == 2
    with pytest.raises(ValueError):
        paired_prefix([3, 5, 6, 7], [9, 42, 61, 7], {42: 5, 61: 6})
    with pytest.raises(ValueError):
        paired_prefix([3, 5], [3], {})
