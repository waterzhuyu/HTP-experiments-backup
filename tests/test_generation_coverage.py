"""Exercise actual Accelerate sharding, including its even-batch tail repeats."""
import math

import pytest
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader


@pytest.mark.parametrize('world',[1,2,4])
@pytest.mark.parametrize('samples',[3,33,60288])
def test_inference_shards_attempt_every_id_without_dropping_tail(world,samples):
    rank_ids=[]
    for rank in range(world):
        loader=DataLoader(list(range(samples)),batch_size=16,shuffle=False,drop_last=False)
        shard=prepare_data_loader(loader,num_processes=world,process_index=rank,
            put_on_device=False,rng_types=[],split_batches=False,even_batches=True)
        rank_ids.append([int(x) for batch in shard for x in batch])
    attempted=[x for ids in rank_ids for x in ids]
    assert set(attempted)==set(range(samples))
    if world==1:
        assert attempted==list(range(samples))
    else:
        expected_slots=math.ceil(samples/(16*world))*16*world
        assert len(attempted)==expected_slots
        assert len({len(ids) for ids in rank_ids})==1
    first_unique=list(dict.fromkeys(attempted))
    assert len(first_unique)==samples
