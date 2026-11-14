"""Selected10% E5 observed-input contracts and own certified model binding."""
import json

import torch

from .common import ROOT, sha256
from .stage2_pilot10_encoding import input_batches, input_contract as road_contract
from .stage2_prefix import checked_pair
from .stage3_e5_encoding import layout as observed_layout, export_e5_chunk, validate_encoded_row
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_training import code_paths, verify_code, rule_for, no_live_output
from .stage3_e5_pilot10_model_source import load_terminal_e5_pilot10


def load_model(a):
    terminal=owned(a.model_terminal);no_live_output(terminal)
    r=json.loads((terminal/'run.json').read_text())
    required=dict(kind='stage3_e5_pilot10_tokenizer_terminal_verification',status='passed',
        experiment_id=terminal.name,city=a.city,layout=a.layout,seed=42,device='cpu',cpu_threads=1,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        full_dispatch_allowed=False,test_dispatch_allowed=False)
    if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in required.items()):
        raise ValueError('Own passed E5 pilot10 CPU model terminal required')
    model,source,rule,proof=load_terminal_e5_pilot10(a.tokenizer,city=a.city,layout=a.layout,
        manifest_path=a.manifest,cost_run=a.cost_run,cost_terminal=a.cost_terminal)
    if r.get('provenance')!=proof:
        raise ValueError('CPU terminal differs from explicit own E5 model')
    e=source['evidence']
    for name,digest in e.hashes.copy().items():
        if r.get('source_sha256',{}).get(name)!=digest:
            raise ValueError('Model terminal source inventory differs')
    verify_code(r,e,code_paths(ROOT/'src/htp_reproduction/verify_stage3_e5_pilot10_tokenizer.py'))
    for name,digest in r['source_sha256'].items():e.check(name,digest)
    if e.record(terminal/'run.json')!=r:raise ValueError('Model terminal changed during authentication')
    e.recheck()
    certificate=dict(path=str(terminal),sha256=sha256(terminal/'run.json'),git_revision=r['git_revision'])
    return model,source,rule,proof,certificate


def input_contract(item,*,view,layout,num_roads):
    rule=rule_for(layout)
    contract=road_contract(item,view=view,variant='E3-c',num_roads=num_roads)
    if contract['status']=='missing_match_input':return contract
    if view=='full_native':
        r=item['record'];route,occ,times,gps=r['path'],item['occurrence'],r['time_seq'],r['gps_seq']
    else:
        v,m=item;v,route,occ=checked_pair(v,m,num_roads)
        times,gps=v.timestamps_s,v.lonlat
    blocks=observed_layout(route,occ,times,gps,rule)
    contract.update(block_counts=[b.count for b in blocks if b.count],
        block_duration_s=[b.duration_s for b in blocks if b.count])
    return contract


def validate_row(row,*,view,layout,num_roads):
    rule_for(layout)
    validate_encoded_row(row,view=view,num_roads=num_roads)
    digest=row.get('selected_input_sha256','')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Every native/prefix row needs original-input SHA')
    if row.get('length_bits') is not None:raise ValueError('E5 duration grammar does not use legacy parity bits')


def export_chunk(model,payload,*,view,layout,cfg):
    rule=rule_for(layout)
    if (any(p.device.type!='cpu' or p.dtype!=torch.float32 or p.requires_grad for p in model.parameters())
            or any(m.training for m in model.modules())):
        raise ValueError('Frozen CPU FP32 eval model required')
    items=payload if view=='full_native' else list(zip(*payload,strict=True))
    if not items:raise ValueError('Nonempty observed encoding shard required')
    rows=[]
    for item in items:
        contract=input_contract(item,view=view,layout=layout,num_roads=cfg['num_roads'])
        if contract['status']=='missing_match_input':row=contract
        else:
            one=[item] if view=='full_native' else ([item[0]],[item[1]])
            row=export_e5_chunk(model,one,view=view,rule=rule,cfg=cfg)[0]
            # Producer and separate raw-input support construction must agree.
            if any(k in row and row[k]!=v for k,v in contract.items()):
                raise ValueError('Encoder support differs from observed E5 rule contract')
            row.update(contract)
        validate_row(row,view=view,layout=layout,num_roads=cfg['num_roads']);rows.append(row)
    return rows
