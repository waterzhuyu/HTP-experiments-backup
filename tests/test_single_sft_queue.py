import copy
from htp_reproduction.queue_single_sft import smoke_ready


def test_full_sft_requires_completed_two_steps_finite_loss_and_token_updates():
    r=dict(status='completed',global_step=2,world_size=1,effective_batch=64,
        new_token_sample_max_update={'tokens':.01},train_result={'train_loss':2.},
        loss_normalization={'model_accepts_loss_kwargs':True,'average_tokens_across_devices':True})
    assert smoke_ready(r)
    for key,value in [('status','failed'),('global_step',1),('world_size',4),('effective_batch',16),
        ('new_token_sample_max_update',{'tokens':0.}),('train_result',{'train_loss':float('nan')}),
        ('loss_normalization',{'model_accepts_loss_kwargs':False,'average_tokens_across_devices':True})]:
        bad=copy.deepcopy(r);bad[key]=value;assert not smoke_ready(bad)
