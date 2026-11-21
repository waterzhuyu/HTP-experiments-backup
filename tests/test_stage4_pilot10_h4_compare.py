import pytest

from htp_reproduction.stage4_pilot10_h4_compare import HTP_HIGHER, HTP_LOWER, differences, htp_error


def test_paired_h4_directions_dont_hide_drops_or_undefined_references():
    base = dict(coverage=(.8, True), pr_distance=(50., False),
                absent_metric=(None, False), zero=(0., True), htp_error_E=(0., False))
    joint = dict(coverage=(.7, True), pr_distance=(40., False),
                 absent_metric=(2., False), zero=(.01, True), htp_error_E=(.01, False))
    result = differences(base, joint)
    assert set(result) == set(base)
    assert result['coverage']['exceeds_three_percent_drop'] is True
    assert result['pr_distance']['relative_improvement'] == pytest.approx(.2)
    assert result['absent_metric']['signed_improvement'] is None
    assert result['zero']['signed_improvement'] == .01
    assert result['zero']['relative_improvement'] is None
    assert result['htp_error_E']['relative_improvement'] == pytest.approx(-10000.)


def test_pairwise_error_uses_all_original_orientations_and_requires_each_defined():
    spatial = {'htp8': {**dict.fromkeys(HTP_LOWER, .1), **dict.fromkeys(HTP_HIGHER, .7)}}
    assert htp_error(spatial) == pytest.approx(.2)
    spatial['htp8']['PR_Dist'] = None
    assert htp_error(spatial) is None
