"""Isolate official relative paths without modifying vendor source files."""
from pathlib import Path
import yaml
from .common import UPSTREAM, dump_json


def link_once(path, target):
    path=Path(path);target=Path(target).resolve()
    if path.exists() or path.is_symlink():
        if path.resolve()!=target:raise FileExistsError(f'{path} points to a different artifact')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    path.symlink_to(target,target_is_directory=target.is_dir())


def prepare_runtime(runtime_root, tokenizer_run, corpus, microbatch=16, smoke_steps=0, checkpoint_steps=0):
    runtime_root=Path(runtime_root);tokenizer_run=Path(tokenizer_run).resolve();corpus=Path(corpus).resolve()
    stage1=yaml.safe_load((tokenizer_run/'stage1_config.yaml').read_text())
    city=stage1['city'];exp=stage1['args_settings']['exp_name']
    if tokenizer_run.name!=exp:raise ValueError('Source experiment name does not match directory')
    if microbatch<1 or 16%microbatch:raise ValueError('Microbatch must divide original per-rank batch16')
    work=runtime_root/'work';work.mkdir(parents=True,exist_ok=False)
    config_dir=work/'config'/city;config_dir.mkdir(parents=True)
    config=yaml.safe_load((UPSTREAM/f'config/{city}/stage2_config.yaml').read_text())
    training=config['training_args']
    training['per_device_train_batch_size']=microbatch
    training['gradient_accumulation_steps']=16//microbatch
    training['deepspeed']=str(UPSTREAM/'config/ds_config.json')
    if checkpoint_steps:
        training['save_strategy']='steps';training['save_steps']=checkpoint_steps;training['save_total_limit']=3
    if smoke_steps:
        training['max_steps']=smoke_steps
        # Never collide with the full SFT adapter path under the same RQ run.
        training['output_dir']='stage2_engineering_smoke'
    (config_dir/'stage2_config.yaml').write_text(yaml.safe_dump(config))
    # Each SFT experiment owns its output/config directory. Linking the entire
    # RQ directory would let a later smoke or retry overwrite an earlier adapter.
    experiment_work=work/'logs'/city/exp
    experiment_work.mkdir(parents=True)
    link_once(experiment_work/'stage1_config.yaml',tokenizer_run/'stage1_config.yaml')
    link_once(experiment_work/'data',corpus)
    link_once(runtime_root/'traj_dataset',Path(stage1['data_dir']))
    result=dict(work=str(work.resolve()),city=city,exp_name=exp,stage2_config=config,
        tokenizer_run=str(tokenizer_run),corpus=str(corpus),data_root=stage1['data_dir'],
        experiment_work_dir=str(experiment_work.resolve()))
    dump_json(runtime_root/'ready.json',result)
    return result
