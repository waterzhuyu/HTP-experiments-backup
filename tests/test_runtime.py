from pathlib import Path
import pytest
import yaml
from htp_reproduction.runtime import prepare_runtime, link_once, sft_batch_plan


def test_official_paths_resolve_to_intended_artifacts(tmp_path):
    source=tmp_path/'rq'/'example';source.mkdir(parents=True)
    data=tmp_path/'data';data.mkdir();corpus=tmp_path/'corpus';corpus.mkdir()
    (source/'stage1_config.yaml').write_text(yaml.safe_dump(dict(city='chengdu',
        data_dir=str(data),args_settings=dict(exp_name='example'))))
    result=prepare_runtime(tmp_path/'runtime',source,corpus,microbatch=4)
    work=Path(result['work'])
    assert (work/'logs/chengdu/example/data').resolve()==corpus
    assert (work/'../traj_dataset').resolve()==data
    config=result['stage2_config']['training_args']
    assert config['per_device_train_batch_size']*config['gradient_accumulation_steps']==16
    assert config['num_train_epochs']==2
    assert config['output_dir']=='stage2_oov_ckpt_5e-4'
    assert not (source/'data').exists()
    assert not (source/'stage2_config.yaml').exists()
    second=prepare_runtime(tmp_path/'runtime_second',source,corpus,microbatch=16,smoke_steps=1)
    first_dir=Path(result['experiment_work_dir']);second_dir=Path(second['experiment_work_dir'])
    assert first_dir!=second_dir
    (first_dir/'saved_adapter_marker').write_text('first experiment')
    assert not (second_dir/'saved_adapter_marker').exists()
    link_once(source/'data',corpus)
    with pytest.raises(FileExistsError):link_once(source/'data',data)


@pytest.mark.parametrize('world',[1,2,4])
@pytest.mark.parametrize('microbatch',[1,2,4,8,16])
def test_all_supported_sft_hardware_plans_preserve_global64(world,microbatch):
    plan=sft_batch_plan(world,microbatch)
    assert world*microbatch*plan['gradient_accumulation_steps']==64
    assert plan['effective_batch']==64
