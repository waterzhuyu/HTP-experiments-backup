import numpy as np
import pytest
from safetensors.numpy import save_file

from htp_reproduction.stage4_pilot10_token_init_dynamics import displacement, loss_summary, saved_rows


def test_loss_uses_supervised_token_counts_and_exact_order():
    events = [
        dict(preflight=dict(epoch=1, update=1, target_tokens=2), loss=3., supervised_tokens=2),
        dict(preflight=dict(epoch=1, update=2, target_tokens=6), loss=1., supervised_tokens=6),
        dict(preflight=dict(epoch=2, update=3, target_tokens=4), loss=2., supervised_tokens=4),
    ]
    result = loss_summary(events, steps=3, target_tokens=12, epochs=2)
    assert result['overall']['loss_per_target_token'] == pytest.approx(20 / 12)
    assert [x['loss_per_target_token'] for x in result['epoch']] == [1.5, 2.]
    assert len(result['windows']) == 1
    with pytest.raises(ValueError, match='ordered'):
        loss_summary(events[::-1], steps=3, target_tokens=12, epochs=2)
    with pytest.raises(ValueError, match='cover every'):
        loss_summary(events, steps=3, target_tokens=13, epochs=2)


def test_displacement_reads_rq_rows_from_added_vocabulary_order(tmp_path):
    path = tmp_path / 'adapter.safetensors'
    vocabulary_order = list(range(27, 507)) + [10]
    rq_order = [vocabulary_order[-2]] + vocabulary_order[:-2]
    weights = np.arange(481 * 2, dtype=np.float32).reshape(481, 2)
    save_file({'base.embed.token_adapter.trainable_tokens_delta': weights}, str(path))
    initial = saved_rows(path, vocabulary_order, rq_order, width=2)
    assert np.array_equal(initial[0], weights[-2])
    assert np.array_equal(initial[1], weights[0])
    final = initial.copy()
    final[0, 0] += 4
    final[32, 1] -= 2
    result = displacement(initial, final)
    assert result['1']['rows_changed'] == result['2']['rows_changed'] == 1
    assert result['1']['displacement_rms_l2'] == pytest.approx(4 / np.sqrt(32))
    assert result['2']['displacement_rms_l2'] == pytest.approx(2 / np.sqrt(64))
    assert [result[str(i)]['rows'] for i in (1, 2, 3, 4)] == [32, 64, 128, 256]
    with pytest.raises(ValueError, match='uniquely'):
        saved_rows(path, vocabulary_order, [rq_order[0], rq_order[0]], width=2)
