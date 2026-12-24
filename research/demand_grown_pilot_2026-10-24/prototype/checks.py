"""Numerical, gradient, dependency, persistence, generator, and budget checks."""
import json
import torch
from model import DemandGrown, LazyTree, CONFIG, all_masks
from cost import feature_cost, packet_admit
from data import Generator


def run_checks():
    torch.set_num_threads(1)
    model=DemandGrown()
    assert sum(p.numel() for p in model.parameters())==11820
    result={'parameters':11820,'checks':[]}
    max_error=0.
    with torch.no_grad():
        for n in (16,64,128,256):
            ids=torch.randint(1,32,(1,n))
            ref=model.tree(ids)[0]
            lazy=LazyTree(model,ids[0].tolist())
            actual=lazy.roots(list(range(12)))
            err=(ref-actual).abs().max().item()
            max_error=max(max_error,err)
            assert err<=1e-6
            old=dict(lazy.stats)
            assert torch.equal(actual,lazy.roots(list(range(12))))
            assert lazy.stats['internal_features']==old['internal_features']
            for mask in (0,1,17,127,1023):
                channels=[0,1]+[j+2 for j in range(10) if mask>>j&1]
                x=LazyTree(model,ids[0].tolist())
                pred=x.predict(channels)
                expected=model.logits(ref[None],all_masks()[mask:mask+1]).log_softmax(-1)[0]
                assert (pred-expected).abs().max()<=1e-6
                expected_cost=feature_cost(n,mask)
                for key in ('internal_features','leaf_features','cache_checks','cache_hits',
                            'index_ops','arithmetic','nonlinear','lookups','bytes_read','bytes_written'):
                    assert x.stats[key]==expected_cost[key], (n,mask,key,x.stats[key],expected_cost[key])
            result['checks'].append(f'lazy_eager_and_cost_parity_N{n}')

        # PAD replacement within capacity then doubling; unchanged spans survive.
        x=LazyTree(model,[1,2,3,4,5,6,7,0])
        x.roots(list(range(12)))
        before={k:v.clone() for k,v in x.cache.items() if k[0]+(1<<k[1])<=4}
        for token in (8,9):
            x.append(token)
            actual=x.predict(list(range(12)))
            padded=x.tokens+[0]*(x.capacity-len(x.tokens))
            roots=model.tree(torch.tensor([padded]))
            ref=model.logits(roots,q=x.q).log_softmax(-1)[0]
            assert (actual-ref).abs().max()<=1e-6
            assert all(k in x.cache and torch.equal(v,x.cache[k]) for k,v in before.items())
        assert x.capacity==16
        result['checks'].append('PAD_append_GRU_invalidation_and_capacity_doubling')
        allowed,delta=packet_admit(128,0,2,0,100)
        assert not allowed and delta>0
        result['checks'].append('atomic_packet_rejects_insufficient_budget')

    # Exercise nonzero values as well: otherwise underflow makes parity trivial.
    with torch.no_grad():
        model.E.weight.uniform_(.4,.8)
        model.bias.uniform_(.1,.3)
        model.weights.uniform_(.4,.6)
        ids=torch.randint(1,32,(1,128))
        a=model.tree(ids)[0]
        b=LazyTree(model,ids[0].tolist()).roots(list(range(12)))
        assert (a-b).abs().max()<=1e-6 and a.abs().min()>.01
        result['checks'].append('nondegenerate_value_parity_test_fixture_only')

    # Autograd versus central difference, on the test fixture only, not trained weights.
    model.zero_grad()
    value=model.tree(ids).sum()
    value.backward()
    analytic=model.weights.grad[6,0,0].item()
    with torch.no_grad():
        old=model.weights[6,0,0].item()
        model.weights[6,0,0]=old+.001
        plus=model.tree(ids).sum().item()
        model.weights[6,0,0]=old-.001
        minus=model.tree(ids).sum().item()
        model.weights[6,0,0]=old
    numeric=(plus-minus)/.002
    assert abs(analytic-numeric)<.001,(analytic,numeric)
    result['checks'].append('bilinear_autograd_finite_difference')
    result['finite_difference']={'analytic':analytic,'numeric':numeric}

    sets={}
    for split,seed in CONFIG['data_seeds'].items():
        g=Generator(split,seed)
        shapes=set()
        for n in (128,256):
            for relational in (False,True):
                _,_,worlds=g.batch(n,relational,20,pairs=True)
                assert all(w['counterfactual_label']!=w['label'] for w in worlds)
                if relational:
                    shapes.update(w['shape'] for w in worlds)
        sets[split]=(g.seen,shapes)
    names=list(sets)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            assert not sets[a][0]&sets[b][0]
            assert not sets[a][1]&sets[b][1]
    result['checks'].append('balanced_generator_counterfactual_and_shape_split_smoke')
    result['max_lazy_eager_abs_error']=max_error
    result['status']='passed'
    return result


if __name__=='__main__':
    print(json.dumps(run_checks(),indent=2))
