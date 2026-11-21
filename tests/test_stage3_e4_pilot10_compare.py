import pytest

from htp_reproduction.stage3_e4_pilot10_compare import improvement
from htp_reproduction.stage4_pilot10_h4_compare import HTP_HIGHER, HTP_LOWER


def both(error=.2,coverage=1.,top1=.5,scored=10):
    return dict(given_route=dict(requested_samples=12,valid_generation_coverage=coverage,
        spatial=dict(htp8={**{k:error for k in HTP_LOWER},**{k:1-error for k in HTP_HIGHER}},
                     additional=dict(pr_wasserstein_m=2.)),
        physical=dict(speed_js_all_trips_extended=.1,longest_stop_js_all_trips_extended=.2,
                      point_count_js_all_trips_extended=.1)),
        next_road=dict(requested_trips=12,has_next_road=dict(trips=scored,acc_at_1=top1,acc_at_5=.9)))


def test_five_percent_gps_margin_and_one_point_understanding_gate():
    result=improvement(both(),both(error=.21,coverage=.95,top1=.51))
    assert result['passed']
    assert result['generation']['relative_htp_degradation']==pytest.approx(.05)
    assert not improvement(both(),both(error=.211,coverage=.95,top1=.51))['passed']
    assert not improvement(both(),both(error=.21,coverage=.949,top1=.51))['passed']
    assert not improvement(both(),both(error=.21,coverage=.95,top1=.509))['passed']


def test_ambiguous_or_mismatched_labels_cannot_enter_paired_gate():
    with pytest.raises(ValueError,match='denominators'):
        improvement(both(),both(scored=9))
    missing=both()
    missing['given_route']['spatial']['htp8']['PR_Dist']=None
    result=improvement(both(),missing)
    assert result['generation']['relative_htp_degradation'] is None
    assert not result['passed']
