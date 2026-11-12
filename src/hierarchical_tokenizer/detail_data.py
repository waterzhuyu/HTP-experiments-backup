"""Cache frozen decoder features from existing codes, using oracle native lengths."""
import argparse
from functools import partial
import json
from pathlib import Path
import pickle
import time
import numpy as np
import shapely
import torch
from torch.utils.data import DataLoader
from .common import dump_json,revision,sha256
from .data import collate
from .detail_head import tangent_basis
from .diagnostics import length_state
from .geometry import project
from .language_data import load_tokenizer_run
from .segments import parse_blocks


@torch.no_grad()
def extract_detail(model,records,rows,cache,cfg):
    geos=[np.asarray(shapely.from_wkt(w).coords) for w in cache['road_wkt']]
    metric_geos=[project(g,cache['city']) for g in geos]
    lookup={r['index']:r for r in rows};result=[];captured=[]
    def capture(module,args,output):captured.append(output[0])
    hook=model.decoder.register_forward_hook(capture)
    loader=DataLoader(records,batch_size=8,shuffle=False,collate_fn=partial(collate,mode=cfg['mode'],
        city=cache['city'],road_geo=geos,feature_mode=cfg['feature_mode']))
    try:
        for cpu in loader:
            all_codes=[]
            for record,blocks in zip(cpu['records'],cpu['blocks'],strict=True):
                parsed=parse_blocks(lookup[int(record['index'])]['answer'],model.quantizer.n_embed,model.code_prefixes)
                if len(parsed)!=len(blocks):raise ValueError('Detail block count differs')
                for (road,codes,duration),b in zip(parsed,blocks,strict=True):
                    if road!=b['road'] or (codes is None)!=b['empty'] or duration!=(None if b['empty'] else b['duration']):
                        raise ValueError('Detail road/empty/duration alignment differs')
                    if codes is not None:all_codes.append(codes)
            codes=torch.tensor(all_codes,dtype=torch.long)
            quant=model.quantizer.encode(codes.T)
            lengths,parities=length_state(cpu['lengths'])
            captured.clear();percent,offsets,mask=model.decode(quant,cpu,lengths,parities)
            if len(captured)!=1:raise ValueError('Expected one frozen decoder feature tensor')
            features=captured.pop();mapping={(int(o),int(s)):k for k,(o,s) in enumerate(zip(cpu['owner'],cpu['slot'],strict=True))}
            for owner,(record,blocks) in enumerate(zip(cpu['records'],cpu['blocks'],strict=True)):
                saved=[]
                for slot,b in enumerate(blocks):
                    if b['empty']:continue
                    k=mapping[(owner,slot)];n=len(b['indices']);road=b['road']
                    if int(mask[k].sum())!=n:raise ValueError('Decoded native length differs')
                    fraction=percent[k,:n].cumsum(0).cpu().numpy()
                    true_fraction=np.cumsum(b['target_percent'])
                    basis_true=tangent_basis(metric_geos[road],true_fraction)
                    basis_pred=tangent_basis(metric_geos[road],fraction)
                    local=np.einsum('ni,nij->nj',b['dxy'],basis_true).astype(np.float32)
                    cadence=15. if cache['city']=='porto' else 10.
                    gap=np.r_[cadence,np.diff(b['times'])]/cadence
                    if np.any(gap<=0):raise ValueError('Nonpositive detail sampling gap')
                    saved.append(dict(hidden=features[k,:n].cpu().numpy().copy(),target_local=local,
                        basis_pred=basis_pred.astype(np.float32),fraction_pred=fraction,
                        baseline_offset_m=(offsets[k,:n].cpu().numpy()*30).copy(),
                        reference_gps=b['reference_gps'].copy(),road=road,time=b['times'].copy(),gap_ratio=gap.astype(np.float32)))
                result.append(dict(index=int(record['index']),blocks=saved))
    finally:hook.remove()
    if [r['index'] for r in result]!=[r['index'] for r in rows]:raise ValueError('Detail trip order differs')
    return result


def run(args):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);source=Path(args.corpus)
    meta=json.loads((source/'run.json').read_text())
    with open(source/'corpus.pkl','rb') as f:corpus=pickle.load(f)
    model,cache,cfg=load_tokenizer_run(meta['tokenizer_run'],torch.device('cpu'))
    if cfg['mode']!='road' or model.quantizer_type!='rq':raise ValueError('Detail pilot requires road RQ')
    if sha256(Path(meta['tokenizer_run'])/'best.pt')!=meta['checkpoint_sha256'] or sha256(cfg['cache'])!=meta['cache_sha256']:
        raise ValueError('Detail source checkpoint/cache changed')
    resolved=dict(experiment_id=out.name,kind='detail_frozen_features',status='running',git_revision=rev,seed=42,
        city=cache['city'],corpus=str(source),corpus_sha256=sha256(source/'corpus.pkl'),corpus_metadata=meta,
        device='cpu',optimizer_steps=0,alignment='Existing full-trip codes, oracle native point counts/parities/time anchors; no new encoding and no LLM generation')
    dump_json(out/'run.json',resolved)
    try:
        result={split:extract_detail(model,cache['data'][split][:len(rows)],rows,cache,cfg) for split,rows in corpus.items()}
        result['road_wkt']=cache['road_wkt'];result['city']=cache['city']
        result['source_trunk']={k:v.detach().cpu() for k,v in model.dxy_head[0].state_dict().items()}
        with open(out/'features.pkl','wb') as f:pickle.dump(result,f)
        metrics=dict(samples={s:len(result[s]) for s in ['train','validation']},
            blocks={s:sum(len(r['blocks']) for r in result[s]) for s in ['train','validation']},
            points={s:sum(len(b['hidden']) for r in result[s] for b in r['blocks']) for s in ['train','validation']},
            source_codes_preserved=True,features_sha256=sha256(out/'features.pkl'),elapsed_seconds=time.monotonic()-started)
        dump_json(out/'metrics.json',metrics);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=metrics['elapsed_seconds']))
        print(json.dumps(metrics),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--output',required=True);run(p.parse_args())
