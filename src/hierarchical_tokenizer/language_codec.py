"""Atomic trajectory vocabulary and route-conditioned generation grammar."""
import re

from .segments import code_schema, parse_blocks


def special_tokens(num_roads, sizes=(32,64,128,256), prefixes=('a','b','c','d')):
    code_schema(sizes,prefixes)
    return ['<traj>','<end>','<seg>','<empty>'] + [f'<road_{i}>' for i in range(num_roads)] + [
        f'<{prefix}_{i}>' for prefix,size in zip(prefixes,sizes,strict=True) for i in range(size)
    ] + [f'<dur_{i}>' for i in range(16)]


def atomic_ids(tokenizer,tokens):
    result={t:int(tokenizer.convert_tokens_to_ids(t)) for t in tokens}
    if len(set(result.values()))!=len(tokens):raise ValueError('Trajectory tokens collide')
    for t,i in result.items():
        if tokenizer.encode(t,add_special_tokens=False)!=[i]:raise ValueError(f'Non-atomic trajectory token: {t}')
    return result


class RouteGrammar:
    """Every supplied route occurrence is emitted; EMPTY is learned, not supplied.

    road8 permits at most 24 extra blocks, the fixed 200-point preprocessing
    maximum divided by eight minus one. No per-example true count is supplied.
    """
    def __init__(self, route, token_ids, sizes=(32,64,128,256), prefixes=('a','b','c','d'), mode='road'):
        code_schema(sizes,prefixes)
        if mode not in {'road','road8'}:raise ValueError(mode)
        self.route=list(map(int,route));self.ids=token_ids;self.sizes=sizes;self.prefixes=prefixes
        if not self.route or any(a==b for a,b in zip(self.route,self.route[1:])):
            raise ValueError('Route must have nonambiguous occurrences')
        self.road_ids=[token_ids[f'<road_{r}>'] for r in self.route]
        self.layers=[[token_ids[f'<{p}_{i}>'] for i in range(s)] for p,s in zip(prefixes,sizes,strict=True)]
        self.durations=[token_ids[f'<dur_{i}>'] for i in range(16)]
        self.max_extra=24 if mode=='road8' else 0

    def allowed(self, generated):
        ids=self.ids;phase='start';road=-1;extra=0;any_live=False;road_live=False;last_live=False;layer=0
        for offset in range(len(generated)+1):
            repeat=road>=0 and last_live and extra<self.max_extra
            if phase=='start':allowed=[ids['<traj>']]
            elif phase=='seg':allowed=[ids['<seg>']]
            elif phase=='road':
                choices=([road] if repeat else [])+([road+1] if road+1<len(self.route) else [])
                allowed=[self.road_ids[j] for j in choices]
            elif phase=='payload':
                allow_empty=not road_live and not (road==len(self.route)-1 and not any_live)
                allowed=self.layers[0]+([ids['<empty>']] if allow_empty else [])
            elif phase=='code':allowed=self.layers[layer]
            elif phase=='duration':allowed=self.durations
            elif phase=='after':
                allowed=([ids['<end>']] if road==len(self.route)-1 else [])
                if road<len(self.route)-1 or repeat:allowed=allowed+[ids['<seg>']]
            elif phase=='done':allowed=[]
            else:raise AssertionError(phase)
            if offset==len(generated):return allowed
            token=int(generated[offset])
            if token not in allowed:raise ValueError(f'Illegal token at offset {offset} in phase {phase}')
            if phase=='start':phase='seg'
            elif phase=='seg':phase='road'
            elif phase=='road':
                chosen=next(j for j in choices if self.road_ids[j]==token)
                if chosen==road:extra+=1
                else:road_live=False
                road=chosen;phase='payload'
            elif phase=='payload':
                if token==ids['<empty>']:last_live=False;phase='after'
                else:
                    any_live=True;road_live=True;last_live=True;layer=1
                    phase='duration' if len(self.layers)==1 else 'code'
            elif phase=='code':
                layer+=1;phase='duration' if layer==len(self.layers) else 'code'
            elif phase=='duration':phase='after'
            elif phase=='after':phase='done' if token==ids['<end>'] else 'road'
        raise AssertionError('Unreachable')

    def validate(self,text):
        parse_blocks(text,self.sizes,self.prefixes)
        words=re.findall(r'<[^>]+>',text)
        try:values=[self.ids[t] for t in words]
        except KeyError as exc:raise ValueError('Unknown trajectory token') from exc
        if self.allowed(values):raise ValueError('Incomplete trajectory')
        return values


def supervised_sequence(prompt_ids,answer_ids,eos_id):
    if not prompt_ids or not answer_ids:raise ValueError('Empty prompt or answer')
    target=list(answer_ids)+[int(eos_id)]
    return dict(input_ids=list(prompt_ids)+target,labels=[-100]*len(prompt_ids)+target)


def pad_supervised(rows,pad_id):
    import torch
    size=max(len(r['input_ids']) for r in rows)
    return dict(input_ids=torch.tensor([r['input_ids']+[pad_id]*(size-len(r['input_ids'])) for r in rows]),
        attention_mask=torch.tensor([[1]*len(r['input_ids'])+[0]*(size-len(r['input_ids'])) for r in rows]),
        labels=torch.tensor([r['labels']+[-100]*(size-len(r['labels'])) for r in rows]))
