"""Frozen untrained router interface; no router learning in the oracle pilot."""
import math
import torch
from model import LazyTree
from cost import replay_cost, router_step_cost, work


@torch.no_grad()
def routed_predict(model, tokens, cap, input_characters):
    n=len(tokens)
    ledger=replay_cost(n,0,input_characters)
    if work(ledger)>cap:
        return {'abstained':True,'mask':0,'log_probs':None,'ledger':dict(ledger),
                'status':'base_and_readout_unaffordable; ledger is reservation, not executed work'}
    tree=LazyTree(model,tokens)
    tree.roots([0,1])
    mask=0
    rounds=0
    while mask!=1023:
        k=2+mask.bit_count()
        overhead=router_step_cost(n,k)
        if work(ledger+overhead)>cap:
            break
        ledger+=overhead
        rounds+=1
        channels=[0,1]+[j+2 for j in range(10) if mask>>j&1]
        vals=torch.zeros(12)
        observed=torch.zeros(12)
        for j in channels:
            vals[j]=tree.cache[(0,n.bit_length()-1,j)]
            observed[j]=1
        z=(vals*torch.sigmoid(model.c@tree.q))@model.B
        x=torch.cat((tree.q,z,vals,observed,
                     torch.tensor([(cap-work(ledger))/max(cap,1),math.log2(n)/10])))
        scores=model.router(x)
        feasible=[]
        old=work(replay_cost(n,mask,input_characters))
        for j in range(2,12):
            nxt=mask|(1<<(j-2))
            delta=work(replay_cost(n,nxt,input_characters))-old
            if not observed[j] and work(ledger)+delta<=cap:
                feasible.append(j)
            else:
                scores[j]=-torch.inf
        scores[:2]=-torch.inf
        if not feasible:
            break
        j=int(scores.argmax())
        nxt=mask|(1<<(j-2))
        delta=replay_cost(n,nxt,input_characters)
        # Counter subtraction normally discards negatives; add signed delta.
        prev=replay_cost(n,mask,input_characters)
        ledger.update({key:delta[key]-prev[key] for key in set(delta)|set(prev)})
        tree.roots([j])
        mask=nxt
    channels=[0,1]+[j+2 for j in range(10) if mask>>j&1]
    return {'abstained':False,'mask':mask,'log_probs':tree.predict(channels),
            'ledger':dict(ledger),'rounds':rounds,'actual_feature_trace':dict(tree.stats)}
