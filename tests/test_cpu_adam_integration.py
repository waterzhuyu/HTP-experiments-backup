"""Opt-in environment check; compiles CPU optimizer but never computes on GPU."""
import os
import pytest
import torch


@pytest.mark.skipif(os.environ.get('RUN_DEEPSPEED_CPU_ADAM_TEST')!='1',
                    reason='Explicit JIT environment check; not part of routine unit tests')
def test_cpu_adam_matches_torch_adamw_without_cuda_allocations():
    from deepspeed.ops.adam import DeepSpeedCPUAdam
    before=torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    actual=torch.nn.Parameter(torch.linspace(-1.,1.,257))
    expected=torch.nn.Parameter(actual.detach().clone())
    kwargs=dict(lr=5e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    optimizer=DeepSpeedCPUAdam([actual],adamw_mode=True,**kwargs)
    reference=torch.optim.AdamW([expected],**kwargs)
    for step in range(3):
        grad=torch.cos(torch.arange(257,dtype=torch.float32)*(.1+step*.03))
        actual.grad=grad.clone();expected.grad=grad.clone()
        optimizer.step();reference.step()
        torch.testing.assert_close(actual,expected,rtol=3e-6,atol=1e-7)
    assert actual.device.type=='cpu'
    after=torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    assert after==before==0
