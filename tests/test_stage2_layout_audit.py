import numpy as np
import pytest

from htp_reproduction.stage2_layout_audit import layout_counts, monotone_occurrences
from htp_reproduction.stage2_segments import road_blocks


def test_unique_revisited_road_occurrences_and_skipped_empty_roads():
    a, b = monotone_occurrences([0, 0, 2, 0, 4], [0, 1, 2, 0, 4])
    np.testing.assert_array_equal(a, [0, 0, 2, 3, 4])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('route', [[1, 2, 1], [1, 1], [1, 2, 1, 2, 1]])
def test_unobserved_loops_and_duplicate_roads_are_exposed_as_ambiguous(route):
    a, b = monotone_occurrences([1, 1], route)
    assert (a == 0).all() and (b == len(route) - 1).all()
    assert np.count_nonzero(a != b) == 2


@pytest.mark.parametrize('observed,route', [([3], [1, 2]), ([1, 2, 1], [1, 2]), ([], [0]), ([0], [])])
def test_nonembedding_is_not_silently_filtered(observed, route):
    with pytest.raises(ValueError): monotone_occurrences(observed, route)


@pytest.mark.parametrize('lengths', [[1, 0, 9, 3], [8, 9, 0, 20], [0, 2, 0], [1]])
def test_vectorized_audit_matches_actual_e3_segmentation(lengths):
    occurrence = np.repeat(np.arange(len(lengths)), lengths)
    times = 100 + np.arange(len(occurrence)) * 15
    out = layout_counts(occurrence, times, len(lengths))
    b = road_blocks(np.arange(len(lengths)), occurrence, times, variant='E3-b')
    c = road_blocks(np.arange(len(lengths)), occurrence, times, variant='E3-c')
    assert out['e3b_rq_tuples'] == sum(x.count > 0 for x in b)
    assert out['e3c_rq_tuples'] == sum(x.count > 0 for x in c)
    assert out['empty_roads'] == sum(n == 0 for n in lengths)
    assert out['points'] == sum(lengths)
    assert out['duration_bins'].sum() == sum(n > 0 for n in lengths)


def test_time_irregularity_zero_dt_and_zero_duration_retained():
    out = layout_counts([0, 1, 1], [100, 100, 200], 2)
    assert out['zero_duration_blocks'] == 1
    np.testing.assert_array_equal(out['dt'], [0, 100])
    for times in ([100, 99, 200], [100, np.nan, 200], [100]):
        with pytest.raises(ValueError): layout_counts([0, 1, 1], times, 2)
