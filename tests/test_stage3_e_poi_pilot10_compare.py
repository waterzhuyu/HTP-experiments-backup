import pytest

from htp_reproduction.stage3_e_poi_pilot10_compare import STOP, compare


def gps(js, coverage):
    return dict(requested_samples=2422, physical={STOP: js}, valid_generation_coverage=coverage)


def roads(top1, top5, n=2364):
    return dict(requested_trips=2422, has_next_road=dict(trips=n, acc_at_1=top1, acc_at_5=top5))


def test_poi_frozen_joint_gate_retains_coverage_guard():
    result = compare(gps(.2, .9), gps(.19, .89), roads(.4, .7), roads(.41, .72))
    assert result['joint_passed']
    result = compare(gps(.2, .9), gps(.1, .88), roads(.4,.7), roads(.43,.72))
    assert not result['generation']['passed'] and result['next_road']['passed']


def test_poi_zero_reference_has_no_relative_improvement_and_changed_support_fails():
    result = compare(gps(0, 1), gps(0, 1), roads(.4,.7), roads(.41,.72))
    assert result['generation']['relative_reduction'] is None and not result['joint_passed']
    with pytest.raises(ValueError):
        compare(gps(.2,.9),gps(.18,.9),roads(.4,.7),roads(.41,.72,2363))
