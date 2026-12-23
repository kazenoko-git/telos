"""Frozen abstract instruction ledger, not physical FLOPs or hardware traffic.

See IMPLEMENTATION_NOTES.md. Counts implement the scalar evaluator's declared
trace plus explicit preprocessing/readout/planning; measured latency is separate.
"""
from collections import Counter
import json
import math
from model import ROOT, CONFIG

ROWS = {r['capacity']:r for r in json.loads((ROOT/'accounting_checks.json').read_text())['closure_rows']}
WORK_KEYS = ('arithmetic','nonlinear','lookups','index_ops','cache_checks',
             'bitset_words','selection_ops','tokenization_ops','tree_setup_ops')


def work(c):
    return sum(c.get(k,0) for k in WORK_KEYS)


def readout_cost(k):
    d,v=32,32
    # c dot q, sigmoid, feature*gate, B scaling, vector accumulation.
    ar=k*((2*d-1)+1+2*d)
    ar+=(2*d*d-d)+d                 # Wq and z addition
    ar+=(2*v*d-v)+v                 # vocab head + bias
    ar+=v+(v-1)+v                   # stable log_softmax: shift/sum/shift
    return Counter(arithmetic=ar, nonlinear=k+d+v+1,
                   selection_ops=2*(v-1), index_ops=k,
                   bytes_read=4*(2*k*d+k+d*d+v*d+v+d),
                   bytes_written=4*(d+v))


def setup_cost(capacity, input_characters):
    return Counter(tokenization_ops=input_characters+capacity,
                   tree_setup_ops=capacity+(2*capacity-1),
                   bytes_read=input_characters,
                   bytes_written=4*capacity+(2*capacity-1))


def feature_cost(capacity, mask, eager=False):
    row=ROWS[capacity]
    k=2+mask.bit_count()
    if eager:
        m,l=(capacity-1)*12,capacity*12
        return Counter(internal_features=m,leaf_features=l,arithmetic=6*m,
                       nonlinear=m,lookups=l,index_ops=4*m+l,
                       bytes_read=12*m+8*l,bytes_written=4*(m+l))
    m,l=row['subsets_by_mask_internal_and_leaf'][mask]
    calls=k+4*m
    hits=calls-m-l
    return Counter(internal_features=m,leaf_features=l,cache_checks=calls,
                   cache_hits=hits,index_ops=calls+4*m,arithmetic=6*m,
                   nonlinear=m,lookups=l,bytes_read=12*m+8*l+4*hits,
                   bytes_written=4*(m+l))


def replay_cost(capacity, mask, input_characters, eager=False, planning=True):
    out=setup_cost(capacity,input_characters)
    out+=feature_cost(capacity,mask,eager)
    out+=readout_cost(12 if eager else 2+mask.bit_count())
    if planning and not eager:
        words=math.ceil(((2*capacity-1)*12)/64)
        out['bitset_words']+=3*words*(2+mask.bit_count())
    return out


def router_reservation(capacity):
    return 10*work(router_step_cost(capacity,12))


def router_step_cost(capacity, k):
    words=math.ceil(((2*capacity-1)*12)/64)
    # Conservative recomputed z for observed k roots, router input assembly,
    # scores, masks, feasibility of all 12 actions, and argmax.
    return Counter(arithmetic=1632+20+k*128,nonlinear=8+k,
                   selection_ops=24,index_ops=90+12,bitset_words=12*3*words,
                   bytes_read=4*(836+90+64*k),bytes_written=4*(90+20+32))


def packet_admit(capacity, completed_mask, requested, remaining_work, input_characters):
    """Atomic feasibility utility, used by the frozen router interface."""
    assert 2<=requested<12
    next_mask=completed_mask | (1<<(requested-2))
    before=work(replay_cost(capacity,completed_mask,input_characters))
    after=work(replay_cost(capacity,next_mask,input_characters))
    return max(0,after-before)<=remaining_work, max(0,after-before)
