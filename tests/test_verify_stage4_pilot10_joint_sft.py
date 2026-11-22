import pytest

from htp_reproduction.verify_stage4_pilot10_joint_sft import audit_steps


def test_terminal_binds_each_answer_trace_and_retains_each_epoch_tail():
    trace = [
        dict(update=1, epoch=1, offset=0, samples=64, target_tokens=168, context_tokens=1000,
             task_counts={'given_route': 32, 'travel_type': 32}, token_boundary_sha256='a' * 64),
        dict(update=2, epoch=1, offset=64, samples=3, target_tokens=12, context_tokens=50,
             task_counts={'given_route': 1, 'travel_type': 2}, token_boundary_sha256='b' * 64),
        dict(update=3, epoch=2, offset=0, samples=64, target_tokens=164, context_tokens=985,
             task_counts={'given_route': 32, 'travel_type': 32}, token_boundary_sha256='c' * 64),
        dict(update=4, epoch=2, offset=64, samples=3, target_tokens=18, context_tokens=67,
             task_counts={'given_route': 2, 'travel_type': 1}, token_boundary_sha256='d' * 64),
    ]
    journal = [
        dict(preflight=event, samples=event['samples'], supervised_tokens=event['target_tokens'],
             microbatches=batches, seconds=1, loss=.7, learning_rate=.001, gradient_norm=.9)
        for event, batches in zip(trace, [32, 2, 32, 2], strict=True)
    ]
    totals, positions, last = audit_steps(iter(journal), trace)
    assert totals == dict(updates=4, samples=134, target_tokens=362, context_tokens=2102)
    assert positions == {
        'epoch_001': dict(global_step=2, epoch=1, next_offset=67),
        'epoch_002': dict(global_step=4, epoch=2, next_offset=67),
    }
    assert last == journal[3]
    with pytest.raises(ValueError):
        audit_steps(iter(journal[:-1]), trace)
    with pytest.raises(ValueError, match='attested'):
        broken = dict(journal[-1], preflight=dict(trace[-1], token_boundary_sha256='e' * 64))
        audit_steps(iter([*journal[:-1], broken]), trace)
