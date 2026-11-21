import numpy as np
import pytest

from htp_reproduction.stage3_e3prime_pilot10_pair import (
    block_prior, codebook_metrics, frozen_ridge, generated_block_prior, matched_motion_inputs, paired_gate,
)


def test_prior_uses_time_weights_and_zero_duration_fallback():
    np.testing.assert_allclose(block_prior([10., 20., 30., 40.], [0, 10, 10, 10], [0, 0, 1, 1]),
                               [20. / 15., 35. / 15.])


def test_pair_changes_only_speed_representation_and_respects_empty_road():
    start = 1_600_000_000.
    native = dict(record=dict(path=[2, 1, 0], gps_seq=[[104., 30.6], [104.001, 30.6], [104.002, 30.6]],
                              time_seq=[start, start + 10, start + 20]), occurrence=[0, 0, 2])
    table = np.full((3, 96), 10.)
    matched = matched_motion_inputs(native, table, 'chengdu', 'E3-c')
    np.testing.assert_array_equal(matched['block_ids'], [0, 0, 1])
    np.testing.assert_allclose(matched['decoder_typical'], [10. / 15., 10. / 15.])
    assert matched['absolute_speed'][0] == matched['relative_speed'][0] == 0
    assert (matched['absolute_speed'][1:] > matched['relative_speed'][1:]).all()
    generated = generated_block_prior(table, [2, 2, 0], [0., 10., 20.], [0, 0, 1], start, 'chengdu')
    np.testing.assert_array_equal(generated, matched['decoder_typical'])


def test_probes_preserve_undefined_denominator_and_gate():
    x = np.arange(24, dtype=np.float64).reshape(12, 2)
    y = x + 1.
    y[3] = np.nan
    probe = frozen_ridge(x, y, x[:5], y[:5])
    assert (probe['train_requested'], probe['train_evaluable']) == (12, 11)
    assert (probe['validation_requested'], probe['validation_evaluable']) == (5, 4)
    a = codebook_metrics(np.tile(np.arange(4), (20, 1)))
    r = codebook_metrics(np.tile(np.arange(20)[:, None] % 4, (1, 4)))
    improved = dict(probe, mae=[.8 * v for v in probe['mae']])
    assert paired_gate(a, r, 15., 15., probe, improved)['passed']
    with pytest.raises(ValueError, match='requested and evaluable'):
        paired_gate(a, r, 15., 15., probe, dict(improved, validation_evaluable=3))
