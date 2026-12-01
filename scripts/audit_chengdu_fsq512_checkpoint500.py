import itertools,json,math,sys
from pathlib import Path
import numpy as np
from htp_reproduction.common import sha256
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_sft_run import index_digest

fit,checkpoint=map(Path,sys.argv[1:])
run=json.loads((fit/'run.json').read_bytes())
saved=json.loads((checkpoint/'checkpoint.json').read_bytes())
assert (run['city'],run['variant'],run['quantizer'],run['seed'],run['status'],run['test_dispatch_allowed'])==(
 'chengdu','E3-a','fsq512',42,'running',False)
assert run['git_revision']=='5071089c33ce8a966d4d650587ccc1c8f0bba6e2' and run['budget']['total_updates']==1616
assert run['corpus_sha256']=='c3b04e95e94e3cf2a60e8bc0dac906df8bec477aedfd72087686d7e75d8e1d35'
corpus=Path(run['corpus'])/'run.json'
assert sha256(corpus)==run['corpus_sha256']
source=json.loads(corpus.read_bytes())
ids_path=Path(source['population_manifest'])/'train_traj_ids.npy'
assert sha256(ids_path)==source['source_sha256'][str(ids_path)]
ids=np.load(ids_path,allow_pickle=False)
assert ids.shape==(51653,) and (np.diff(ids)>0).all()
with (fit/'steps.jsonl').open() as h:
    rows=[json.loads(x) for x in itertools.islice(h,500)]
assert len(rows)==500
order=[]
tokens=0
weight=0
groups=itertools.islice(full_epoch_update_indices(len(ids),epoch=0,seed=42,effective_batch=64),500)
for i,(row,group) in enumerate(zip(rows,groups,strict=True),1):
    order.extend(group)
    assert (row['global_step'],row['epoch'],row['samples'],row['epoch_samples'])==(i,1,64,len(order))
    assert row['index_sha256']==index_digest(group) and row['traj_ids_sha256']==index_digest(ids[group])
    assert math.isfinite(row['loss']) and math.isfinite(row['gradient_norm'])
    tokens+=row['supervised_tokens']
    weight+=row['loss']*row['supervised_tokens']
assert len(order)==len(set(order))==32000
progress=dict(global_step=500,epoch=0,epoch_samples=32000,epoch_order_sha256=index_digest(order))
assert progress==saved['progress'] and saved['saved_base_weights'] is False
hashed=sha256(checkpoint/'state.pt')
assert hashed==saved['state_sha256']==run['latest_checkpoint']['state_sha256']
print(json.dumps(dict(checkpoint=str(checkpoint/'state.pt'),sha256=hashed,size=(checkpoint/'state.pt').stat().st_size,
    git=run['git_revision'],seed=42,test_dispatch_allowed=False,step=500,unique_train_trips=32000,
    supervised_tokens=tokens,weighted_loss=weight/tokens,index_order_sha256=index_digest(order),
    trip_order_sha256=index_digest(ids[order]),status=run['status'])))
