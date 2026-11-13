from copy import deepcopy
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from htp_reproduction.stage2_sft_run import check_engineering_record,engineering_groups,update_budget


def test_complete_city_training_budgets_retain_tail():
    ch=update_budget(516534);po=update_budget(513770)
    assert (ch['total_updates'],ch['final_update_samples'],ch['full_samples_over_training'])==(16142,54,1033068)
    assert (po['total_updates'],po['final_update_samples'],po['full_samples_over_training'])==(16056,42,1027540)
    assert update_budget(128)['final_update_samples']==64
    with pytest.raises(ValueError):update_budget(0)


def test_real_maximum_groups_select_exact_untruncated_rows(tmp_path):
    a=tmp_path/'a.parquet';b=tmp_path/'b.parquet'
    pq.write_table(pa.table({'prefix_tokens':list(range(1,51)),'target_tokens':[1]*50}),a)
    pq.write_table(pa.table({'prefix_tokens':[1]*50,'target_tokens':list(range(1,51))}),b)
    class Data:
        shards=[{'path':str(a)},{'path':str(b)}]
        def __len__(self):return 100
    groups=engineering_groups(Data())
    assert len(groups)==2 and all(len(set(g))==64 for g in groups)
    assert groups[0][:4]==[49,99,48,98] and groups[1][:4]==[99,98,97,96]


def records():
    current={k:'same' for k in ['city','variant','task','seed','config','budget','source_task_run_sha256',
        'terminal_verification_sha256','base_model','base_model_files_sha256','source_code_sha256']}
    eng=dict(**current,kind='stage2_task_sft_engineering',status='completed',optimizer_steps=2,
        physical_optimizer_updates=3,checkpoint_replay={'passed':True},real_gpu_loss_equivalence={'dense':1.,'answer_only':1.},
        full_training_completed=False,new_parameter_max_updates={'x.trainable_tokens_delta':.01})
    return eng,current


def test_full_run_requires_successful_matching_real_engineering():
    eng,current=records();check_engineering_record(eng,current)
    for key,value in [('status','running'),('optimizer_steps',1),('full_training_completed',True),
            ('source_code_sha256','changed'),('new_parameter_max_updates',{}),('checkpoint_replay',{'passed':False})]:
        bad=deepcopy(eng);bad[key]=value
        with pytest.raises(ValueError):check_engineering_record(bad,current)
