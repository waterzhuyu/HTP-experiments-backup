"""Replay every physical H4 data update without loading the model or using a GPU."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_pilot10_model_source import owned
from .stage2_text import TaskCollator
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS
from .stage4_pilot10_train_stream import JointTrainPacket


def replay_arm(packet,arm,folder):
    plan=packet.record['arms'][arm]
    collator=TaskCollator(packet.record['pad_token_id'])
    tape=folder/(arm+'_steps.jsonl')
    counts={t:0 for t in ALL_TASKS}
    targets=contexts=samples=updates=checked=0
    chain=hashlib.sha256()
    with tape.open('x') as f:
        for epoch in range(plan['epochs']):
            last_start=0
            rows=0
            for i,batch in enumerate(packet.batches(arm,epoch,materialize=False)):
                start=i*plan['effective_batch']
                last_start=start
                samples+=len(batch.schedule)
                rows+=len(batch.schedule)
                targets+=batch.target_tokens
                contexts+=batch.context_tokens
                updates+=1
                for t,n in batch.task_counts.items():
                    counts[t]+=n
                row=dict(update=updates,epoch=epoch+1,offset=start,samples=len(batch.schedule),task_counts=batch.task_counts,
                         target_tokens=batch.target_tokens,context_tokens=batch.context_tokens,
                         token_boundary_sha256=batch.token_boundary_sha256)
                data=json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
                f.write(data)
                chain.update(data.encode())
            if rows!=plan['examples_per_epoch'] or rows-last_start!=plan['last_batch_each_epoch']:
                raise ValueError('Epoch schedule or retained tail changed')
            for start in sorted({0,last_start}):
                batch=packet.batch(arm,epoch,start)
                material=collator(batch.examples)
                active=material['labels']!=-100
                valid=material['attention_mask'].bool()
                if (int(active.sum())!=batch.target_tokens or int(valid.sum())!=batch.context_tokens
                        or bool(torch.any(active & ~valid))
                        or not torch.equal(material['labels'][active],material['input_ids'][active])):
                    raise ValueError('Physical assistant-only collation failed at epoch boundary')
                checked+=1
    if ((targets,contexts,samples,updates)!=(plan['target_tokens'],plan['context_tokens'],
                                                plan['train_examples'],plan['planned_optimizer_steps'])
            or counts!={t:plan['tasks'][t]['scheduled'] for t in ALL_TASKS}):
        raise ValueError('Replay ledger differs from actual planned token and sample budgets')
    return dict(samples=samples,updates=updates,target_tokens=targets,context_tokens=contexts,
                task_counts=counts,collated_boundary_batches=checked,ledger=tape.name,ledger_sha256=chain.hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--packet-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('Replay is CPU only')
    torch.set_num_threads(1)
    git,out=revision(),owned(a.output)
    hashes={k:sha256(ROOT/k) for k in code_paths(__file__)}
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    r=dict(kind='stage4_pilot10_sft_stream_preflight',status='running',packet=str(owned(a.packet)),
           packet_sha256=a.packet_sha256,seed=42,git_revision=git,source_code_sha256=hashes,
           started_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=0,sft_updates=0,test_dispatch_allowed=False,
           arms={},command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(out/'run.json',r)
    try:
        packet=JointTrainPacket(a.packet,a.packet_sha256)
        r.update(city=packet.record['city'],variant=packet.record['variant'])
        for arm in ARMS:
            r['arms'][arm]=replay_arm(packet,arm,out)
            dump_json(out/'run.json',r)
            print(json.dumps(dict(arm=arm,**r['arms'][arm])),flush=True)
        packet.evidence.recheck()
        for name,info in r['arms'].items():
            if sha256(out/info['ledger'])!=info['ledger_sha256']:
                raise ValueError('Replay ledger changed')
        if any(sha256(ROOT/k)!=v for k,v in hashes.items()):
            raise ValueError('Preflight source changed')
        r.update(status='completed',source_sha256=packet.evidence.hashes)
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start)
        dump_json(out/'run.json',r)


if __name__=='__main__':
    main()
