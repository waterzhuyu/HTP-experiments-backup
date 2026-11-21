"""Deterministic matched-budget H4 G-only, U-only and Joint schedules."""
import math

import numpy as np

from .stage4_pilot10_u_source import U_TASKS

G_TASKS=('given_route','origin_destination')
ALL_TASKS=G_TASKS+U_TASKS
ARMS={'g_only':(1,0),'u_only':(0,1),'joint_1_1':(1,1),'joint_2_1':(2,1),'joint_1_2':(1,2)}
SCHEDULE_DTYPE=np.dtype([('task_index','u1'),('traj_id','<i8')])


def quotas(examples, arm, epoch):
    g,u=ARMS[arm]
    if type(examples) is not int or examples<1 or examples%(g+u):
        raise ValueError('The example count must realize the exact category ratio')
    result={}
    for tasks, weight in ((G_TASKS,g),(U_TASKS,u)):
        if not weight:
            continue
        total=examples//(g+u)*weight
        q,r=divmod(total,len(tasks))
        if q<1:
            raise ValueError('Budget must give each active task at least one example')
        result.update({t:q+int((j-epoch)%len(tasks)<r) for j,t in enumerate(tasks)})
    return result


def materialize(pools, arm, per_epoch, epochs, batch_size, seed=42):
    """Use the same per-task random stream across arms, exhausting it before reuse."""
    if (set(pools)!=set(ALL_TASKS) or type(epochs) is not int or epochs<1 or type(batch_size) is not int or batch_size<1
            or seed!=42):
        raise ValueError('Seven frozen pools and positive shared training budgets required')
    q=[quotas(per_epoch,arm,i) for i in range(epochs)]
    stream, stats={},{}
    for ti,task in enumerate(ALL_TASKS):
        ids, cost = pools[task]
        if (ids.ndim!=1 or not len(ids) or ids.dtype.kind not in 'iu' or len(np.unique(ids))!=len(ids) or np.any(ids<0)
                or cost.shape!=(len(ids),2) or cost.dtype.kind not in 'iu'
                or np.any(cost[:,0]<1) or np.any(cost[:,1]<=cost[:,0])):
            raise ValueError('Each pool needs unique nonempty eligible IDs and target/context token costs')
        total=sum(x.get(task,0) for x in q)
        stats[task]=dict(available=len(ids),scheduled=total,unique=min(total,len(ids)),
                         repeated=max(0,total-len(ids)),unseen=max(0,len(ids)-total),
                         target_tokens=0,context_tokens=0)
        if not total:
            continue
        rng=np.random.default_rng(np.random.SeedSequence([seed,ti+1]))
        order=np.concatenate([rng.permutation(len(ids)) for _ in range(math.ceil(total/len(ids)))])[:total]
        stream[task]=order
        stats[task]['target_tokens'],stats[task]['context_tokens']=map(int,cost[order].sum(0))
    chunks,used=[],{t:0 for t in ALL_TASKS}
    for ei,amounts in enumerate(q):
        block=np.empty(per_epoch,dtype=SCHEDULE_DTYPE)
        cursor=0
        for task,amount in amounts.items():
            order=stream[task][used[task]:used[task]+amount]
            block['task_index'][cursor:cursor+amount]=ALL_TASKS.index(task)
            block['traj_id'][cursor:cursor+amount]=pools[task][0][order]
            used[task]+=amount
            cursor+=amount
        if cursor!=per_epoch:
            raise ValueError('Schedule lost allocated examples')
        rng=np.random.default_rng(np.random.SeedSequence([seed,0,ei]))
        chunks.append(block[rng.permutation(per_epoch)])
    result=dict(epochs=epochs,examples_per_epoch=per_epoch,train_examples=per_epoch*epochs,effective_batch=batch_size,
                planned_optimizer_steps=epochs*math.ceil(per_epoch/batch_size),last_batch_each_epoch=per_epoch%batch_size or batch_size,
                category_ratio=list(ARMS[arm]),per_epoch_task_quotas=q,tasks=stats,
                target_tokens=sum(v['target_tokens'] for v in stats.values()),
                context_tokens=sum(v['context_tokens'] for v in stats.values()))
    return np.stack(chunks),result


def common_full_coverage_capacity(pools):
    """An even quota bound that lets every active task include its full labeled pool."""
    g=len(G_TASKS)*max(len(pools[t][0]) for t in G_TASKS)
    u=len(U_TASKS)*max(len(pools[t][0]) for t in U_TASKS)
    return 6*math.ceil(3*max(g,u)/6)
