import numpy as np
import pytest

from htp_reproduction.stage3_e3prime_pilot10_prior import Moments
from htp_reproduction.stage3_e3prime_pilot10_source import verify_fitted_moments


def test_replay_detects_mutated_prior_calibration():
    roads = np.array(['primary', 'unknown'])
    m = Moments(roads)
    assert m.update(np.array([0]), np.array([1]), np.array([10.]), np.array([5.])) == 1
    table = m.fitted()
    audit = verify_fitted_moments(table, roads, 1)
    assert audit['roads'] == 2 and audit['used_road_bins'] == 1
    table['typical_mps'][0, 0] += 1.
    with pytest.raises(ValueError, match='frozen TRAIN moments'):
        verify_fitted_moments(table, roads, 1)
