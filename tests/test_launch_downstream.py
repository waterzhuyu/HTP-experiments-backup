import pytest
from htp_reproduction.launch_downstream import build_command


def test_launcher_preserves_paths_and_explicit_world_sizes():
    cfg=dict(experiment_id='sft_smoke',tokenizer_run='/path with spaces/rq',corpus='/tmp/corpus',smoke_steps=2)
    cmd=build_command('sft',cfg,[4,5,6,7],29681)
    assert cmd[cmd.index('--tokenizer-run')+1]=='/path with spaces/rq'
    assert cmd[-2:]==['--expected-world-size','4']
    two=build_command('sft',cfg,[4,5],29681)
    assert two[-2:]==['--expected-world-size','2']
    one=build_command('sft',cfg,[4],29681)
    assert one[3]=='torchrun' and one[-2:]==['--expected-world-size','1']
    assert one[one.index('--nproc_per_node')+1]=='1'
    with pytest.raises(ValueError):build_command('sft',cfg,[4,4],29681)
    with pytest.raises(ValueError):build_command('sft',cfg,[4,5,6],29681)
    generation=dict(experiment_id='g',model_run='/m',output='/o',batch_size=16,limit=0,seed=42)
    for devices in [[4],[4,5],[4,5,6,7]]:
        gen=build_command('generate',generation,devices,29685)
        assert gen[-2:]==['--expected-world-size',str(len(devices))]
        assert gen[gen.index('--limit')+1]=='0'
        assert gen[gen.index('--batch-size')+1]=='16'
    with pytest.raises(ValueError):build_command('generate',generation,[4,4],29685)
    with pytest.raises(ValueError):build_command('sft',dict(cfg,unexpected=True),[4,5,6,7],29681)
