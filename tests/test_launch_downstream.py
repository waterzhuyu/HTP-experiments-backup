import pytest
from htp_reproduction.launch_downstream import build_command


def test_launcher_preserves_path_arguments_and_fixed_world_size():
    cfg=dict(experiment_id='sft_smoke',tokenizer_run='/path with spaces/rq',corpus='/tmp/corpus',smoke_steps=2)
    cmd=build_command('sft',cfg,[4,5,6,7],29681)
    assert cmd[cmd.index('--tokenizer-run')+1]=='/path with spaces/rq'
    assert cmd[-2:]==['--expected-world-size','4']
    with pytest.raises(ValueError):build_command('sft',cfg,[4,5],29681)
    with pytest.raises(ValueError):build_command('sft',dict(cfg,unexpected=True),[4,5,6,7],29681)
