"""Frozen tokenizer corpus for route-conditioned, answer-only SFT."""
import argparse
from datetime import datetime
from functools import partial
import json
import os
from pathlib import Path
import pickle
import time
from zoneinfo import ZoneInfo

import numpy as np
import shapely
import torch
from torch.utils.data import DataLoader

from .common import dump_json,revision,sha256
from .data import collate
from .language_codec import RouteGrammar,special_tokens
from .model import BlockRQVAE
from .segments import serialize_blocks
from .train import device_batch


def load_tokenizer_run(run,device):
    run=Path(run);cfg=json.loads((run/'run.json').read_text())
    if cfg.get('prior_condition'):raise ValueError('Observed-time prior not allowed in generation')
    with open(cfg['cache'],'rb') as f:cache=pickle.load(f)
    model=BlockRQVAE(cache['road_emb'],block_position=cfg.get('block_position',True),
        feature_mode=cfg.get('feature_mode','gps'),motion_aux_weight=cfg.get('motion_aux_weight',0.),
        quantizer_type=cfg.get('quantizer_type','rq'),codebook_size=cfg.get('codebook_size',512),
        fsq_levels=cfg.get('fsq_levels',(8,8,8))).to(device).eval()
    checkpoint=torch.load(run/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model']);model.requires_grad_(False)
    return model,cache,cfg


def generation_condition(record,city):
    # Explicit allowlist: no endpoint time, observed count, duration or EMPTY mask.
    zone=ZoneInfo('Asia/Shanghai' if city=='chengdu' else 'Europe/Lisbon')
    start=datetime.fromtimestamp(float(record['time'][0]),zone)
    return dict(city=city,start_time=start.isoformat(),day_type='weekend' if start.weekday()>=5 else 'weekday',
        trip_type=int(record['label']),route=[int(r) for r in record['cpath']])


def generation_prompt(condition):
    return ('Generate the trajectory for the given route and conditions. Output only the trajectory token sequence.\n'
        f"City: {condition['city']}\nDeparture: {condition['start_time']}\nDay type: {condition['day_type']}\n"
        f"Trip type: {condition['trip_type']}\nRoute: "+''.join(f'<road_{r}>' for r in condition['route']))


@torch.no_grad()
def encode_records(model,records,cache,cfg,device):
    geos=[np.asarray(shapely.from_wkt(w).coords) for w in cache['road_wkt']]
    loader=DataLoader(records,batch_size=8,shuffle=False,collate_fn=partial(collate,mode=cfg['mode'],
        city=cache['city'],road_geo=geos,feature_mode=cfg.get('feature_mode','gps')))
    tokens=special_tokens(len(cache['road_wkt']),model.quantizer.n_embed,model.code_prefixes)
    ids={t:i for i,t in enumerate(tokens)};rows=[]
    for cpu in loader:
        _,code,*_=model.encode(device_batch(cpu,device));code=code.cpu().tolist()
        mapping={(int(owner),int(slot)):k for k,(owner,slot) in enumerate(zip(cpu['owner'],cpu['slot'],strict=True))}
        for owner,blocks in enumerate(cpu['blocks']):
            roads=[b['road'] for b in blocks]
            cs=[None if b['empty'] else code[mapping[(owner,slot)]] for slot,b in enumerate(blocks)]
            ds=[None if b['empty'] else b['duration'] for b in blocks]
            text=serialize_blocks(roads,cs,ds,model.quantizer.n_embed,model.code_prefixes)
            record=cpu['records'][owner];condition=generation_condition(record,cache['city'])
            grammar=RouteGrammar(condition['route'],ids,model.quantizer.n_embed,model.code_prefixes,cfg['mode'])
            answer_ids=grammar.validate(text)
            rows.append(dict(index=int(record['index']),traj_id=int(record['traj_id']),
                condition=condition,prompt=generation_prompt(condition),answer=text,answer_tokens=len(answer_ids)))
    return rows


def prepare(args):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    model,cache,cfg=load_tokenizer_run(args.run,torch.device('cuda'))
    metadata=dict(git_revision=rev,status='running',seed=42,city=cache['city'],tokenizer_run=args.run,
        tokenizer_training_revision=cfg['git_revision'],checkpoint_sha256=sha256(Path(args.run)/'best.pt'),
        cache_sha256=sha256(cfg['cache']),tokenizer_config=cfg,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        sample_unit='whole native trip, frozen encoder; no GPS decoder in corpus extraction',
        split='1024 TRAIN / 256 held-out-user validation; exploratory; official test excluded',
        prompt_allowlist=['city','departure time','day type','trip type','complete route'],
        num_roads=len(cache['road_wkt']),sizes=list(model.quantizer.n_embed),prefixes=model.code_prefixes,
        mode=cfg['mode'],model_updates=0)
    dump_json(out/'run.json',metadata)
    try:
        corpus={split:encode_records(model,cache['data'][split][:n],cache,cfg,torch.device('cuda'))
            for split,n in [('train',cfg['train_size']),('validation',cfg['val_size'])]}
        with open(out/'corpus.pkl','wb') as f:pickle.dump(corpus,f)
        summary={split:dict(samples=len(rows),mean_answer_tokens=float(np.mean([r['answer_tokens'] for r in rows])),
            max_answer_tokens=max(r['answer_tokens'] for r in rows)) for split,rows in corpus.items()}
        dump_json(out/'metrics.json',dict(summary=summary,corpus_sha256=sha256(out/'corpus.pkl'),elapsed_seconds=time.monotonic()-started))
        dump_json(out/'run.json',dict(metadata,status='completed',elapsed_seconds=time.monotonic()-started))
        print(json.dumps(summary),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(metadata,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    prepare(p.parse_args())
