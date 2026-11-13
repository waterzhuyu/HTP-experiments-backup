import torch
from htp_reproduction.generate import atomic_batch


def test_atomic_batch_preserves_sampling_rng_and_does_not_leave_partial_file(tmp_path):
    torch.manual_seed(42)
    torch.multinomial(torch.ones(7),5,replacement=True)
    state=torch.get_rng_state()
    expected=torch.multinomial(torch.ones(7),20,replacement=True)
    path=tmp_path/'batch_000000.pt'
    atomic_batch(path,dict(traj_ids=[71],rows=[dict(traj_id=71,raw_text='synthetic')],cpu_rng=state))
    loaded=torch.load(path,weights_only=True,map_location='cpu')
    torch.set_rng_state(loaded['cpu_rng'])
    assert torch.equal(torch.multinomial(torch.ones(7),20,replacement=True),expected)
    assert loaded['traj_ids']==[71]
    assert list(tmp_path.iterdir())==[path]
