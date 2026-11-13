from copy import deepcopy
import json

import numpy as np
import pytest

from htp_reproduction.common import sha256
from htp_reproduction.h1_sources import Evidence,SPLITS
from htp_reproduction.stage2_task_corpus import write_shard
from htp_reproduction.stage2_task_source import TaskCorpus,compare_train_cost


def fixture_corpus(tmp_path,change=None):
    root=tmp_path/'task';root.mkdir();(root/'tokenizer').mkdir();e=Evidence()
    original=tmp_path/'original.json';original.write_text('{}');e.check(original)
    source=dict(city='porto',counts={s:2 for s in SPLITS},cfg={'num_roads':3},evidence=e,
        ids={s:np.array([2*i,2*i+1]) for i,s in enumerate(SPLITS)})
    r=dict(kind='stage2_full_task_corpus',status='completed',seed=42,city='porto',variant='E3-a',task='given_route',
        view='full_native',counts=source['counts'],num_roads=3,full_unique_coverage=6,
        context_capacity=10,vocabulary={'vocabulary_size':20},source_sha256=e.hashes.copy(),source_code_sha256={},splits={})
    for i,split in enumerate(SPLITS):
        (root/split).mkdir();rows=[dict(traj_id=2*i+j,prompt='input',answer='target',input_ids=[1,2,3],
            prefix_tokens=2,target_tokens=1,match_status='full_native') for j in range(2)]
        if change and split=='train':change(rows)
        shard=write_shard(root/split/'chunk_000000.parquet',rows)
        r['splits'][split]=dict(status='completed',full_unique_coverage=True,expected=2,samples=2,shards=[shard])
    for name in ['shared_vocabulary.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json']:(root/name).write_text('{}')
    r['output_sha256']={str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()}
    (root/'run.json').write_text(json.dumps(r));return root,source,r


def test_complete_source_roundtrip_and_post_auth_mutation(tmp_path):
    root,source,r=fixture_corpus(tmp_path);c=TaskCorpus(root,source,variant='E3-a',task='given_route')
    assert [x['traj_id'] for chunk in c.chunks('train') for x in chunk]==[0,1]
    path=root/'validation/chunk_000000.parquet';path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='fingerprint'):list(c.chunks('validation'))


@pytest.mark.parametrize('change',[
    lambda rows:rows[1].update(traj_id=0),
    lambda rows:rows[1].update(traj_id=99),
    lambda rows:rows[1].update(prefix_tokens=1),
    lambda rows:rows[1].update(input_ids=[1,2,99]),
    lambda rows:rows[1].update(answer='')])
def test_invalid_row_rejected_even_with_consistent_shard_hash(tmp_path,change):
    root,source,_=fixture_corpus(tmp_path,change);c=TaskCorpus(root,source,variant='E3-a',task='given_route')
    with pytest.raises(ValueError):list(c.chunks('train'))


@pytest.mark.parametrize('change',[
    lambda r:r.update(status='running'),lambda r:r.update(seed=7),lambda r:r.update(city='chengdu'),
    lambda r:r['source_sha256'].clear(),lambda r:r['output_sha256'].pop('tokenizer/tokenizer.json'),
    lambda r:r['splits']['test'].update(samples=1),
    lambda r:r['splits']['train']['shards'][0].update(path='/tmp/outside.parquet')])
def test_bad_manifest_cannot_be_used_as_training_source(tmp_path,change):
    root,source,r=fixture_corpus(tmp_path);change(r);(root/'run.json').write_text(json.dumps(r))
    with pytest.raises(ValueError):TaskCorpus(root,source,variant='E3-a',task='given_route')


def test_cost_comparison_joins_by_id_and_detects_changed_boundary():
    a=dict(traj_ids=np.array([8,3]),prefix_tokens=np.array([100,200]),
        **{'E3-a_target_tokens':np.array([20,30]),'E3-a_context_tokens':np.array([120,230])})
    assert compare_train_cost([3,8],[200,100],[30,20],a,'E3-a')['rows']==2
    with pytest.raises(ValueError,match='counts'):compare_train_cost([3,8],[201,100],[29,20],a,'E3-a')
    with pytest.raises(ValueError,match='unique'):compare_train_cost([3,3],[200,100],[30,20],a,'E3-a')
