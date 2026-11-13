import copy

import pytest

from htp_reproduction.queue_chengdu_downstream import validate_full_sft


def completed_sft():
    return dict(status='completed',launcher_exit_code=0,kind='official_full_sft',city='chengdu',
        smoke_steps=0,seed=42,world_size=1,train_rows=516534,effective_batch=64,
        resolved_training_arguments=dict(num_train_epochs=2.,max_steps=-1),
        global_step=16142,epoch=2.,corpus_run=dict(smoke_rows=0),train_result=dict(train_loss=1.5))


def test_complete_full_sft_can_feed_downstream():
    validate_full_sft(completed_sft())


@pytest.mark.parametrize('change',[
    dict(smoke_steps=2),dict(train_rows=64),dict(global_step=16141),dict(epoch=1.99),
    dict(effective_batch=32),dict(seed=43),dict(launcher_exit_code=1),dict(status='running'),
    dict(resolved_training_arguments=dict(num_train_epochs=2.,max_steps=100)),
    dict(corpus_run=dict(smoke_rows=64)),dict(train_result=dict(train_loss=float('nan'))),
])
def test_smoke_short_budget_or_failed_source_cannot_feed_full_test(change):
    r=copy.deepcopy(completed_sft());r.update(change)
    with pytest.raises(ValueError):validate_full_sft(r)
