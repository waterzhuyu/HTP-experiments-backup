"""Extract frozen TRAIN/VAL residuals with exact corpus/code/occurrence alignment."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import pickle
import time
import numpy as np
import shapely
import torch
from torch.utils.data import DataLoader
from .common import dump_json,revision,sha256
from .continuous_input import residual_views,fit_normalization
from .data import collate
from .language_data import load_tokenizer_run
from .segments import serialize_blocks
from .train import device_batch


@torch.no_grad()
def extract(model,records,corpus_rows,cache,cfg,device):
    geos=[np.asarray(shapely.from_wkt(w).coords) for w in cache['road_wkt']]
    loader=DataLoader(records,batch_size=8,shuffle=False,collate_fn=partial(collate,mode=cfg['mode'],
        city=cache['city'],road_geo=geos,feature_mode=cfg['feature_mode']))
    lookup={r['index']:r for r in corpus_rows};features=[]
    for cpu in loader:
        latent,*_=model.latent(device_batch(cpu,device));_,codes,*_=model.quantizer(latent)
        q,residual=residual_views(latent,model.layer_vectors(codes));codes=codes.cpu().numpy()
        q=q.cpu().numpy();residual=residual.cpu().numpy()
        mapping={(int(o),int(s)):i for i,(o,s) in enumerate(zip(cpu['owner'],cpu['slot'],strict=True))}
        for owner,blocks in enumerate(cpu['blocks']):
            k=[mapping[(owner,slot)] for slot,b in enumerate(blocks) if not b['empty']]
            full_codes=[None if b['empty'] else codes[mapping[(owner,slot)]].tolist() for slot,b in enumerate(blocks)]
            text=serialize_blocks([b['road'] for b in blocks],full_codes,[None if b['empty'] else b['duration'] for b in blocks],model.quantizer.n_embed,model.code_prefixes)
            index=int(cpu['records'][owner]['index'])
            if text!=lookup[index]['answer']:raise ValueError('Re-extracted codes do not match frozen corpus')
            features.append(dict(index=index,codes=codes[k],quantized=q[k],residual=residual[k]))
    if [r['index'] for r in features]!=[r['index'] for r in corpus_rows]:raise ValueError('Corpus order differs')
    return features


def run(args):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);source=Path(args.corpus)
    meta=json.loads((source/'run.json').read_text())
    with open(source/'corpus.pkl','rb') as f:corpus=pickle.load(f)
    device=torch.device(args.device)
    model,cache,cfg=load_tokenizer_run(meta['tokenizer_run'],device)
    if model.quantizer_type!='rq' or cfg['mode']!='road':raise ValueError('Requires RQ road tokenizer')
    if sha256(Path(meta['tokenizer_run'])/'best.pt')!=meta['checkpoint_sha256'] or sha256(cfg['cache'])!=meta['cache_sha256']:
        raise ValueError('Tokenizer/cache changed')
    resolved=dict(experiment_id=out.name,kind='continuous_features',status='running',git_revision=rev,seed=42,
        corpus=str(source),corpus_sha256=sha256(source/'corpus.pkl'),corpus_metadata=meta,device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),optimizer_steps=0)
    dump_json(out/'run.json',resolved)
    try:
        result={split:extract(model,cache['data'][split][:len(rows)],rows,cache,cfg,device) for split,rows in corpus.items()}
        result['normalization']=fit_normalization(result['train'])
        with open(out/'features.pkl','wb') as f:pickle.dump(result,f)
        metrics=dict(samples={split:len(result[split]) for split in ['train','validation']},
            live_blocks={split:sum(len(r['codes']) for r in result[split]) for split in ['train','validation']},
            normalization_mean=result['normalization']['mean'].tolist(),normalization_rms=result['normalization']['rms'].tolist(),
            features_sha256=sha256(out/'features.pkl'),exact_corpus_match=True,elapsed_seconds=time.monotonic()-started)
        dump_json(out/'metrics.json',metrics);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=metrics['elapsed_seconds']))
        print(json.dumps({k:v for k,v in metrics.items() if k!='normalization_mean'}),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');run(p.parse_args())
