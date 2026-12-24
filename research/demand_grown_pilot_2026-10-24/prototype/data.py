"""Balanced generated worlds with structure-disjoint relational splits."""
from collections import Counter
import hashlib
import random
import torch
from model import CONFIG

VOCAB = {s: i for i, s in enumerate(CONFIG['vocabulary'])}


def expression(rng, depth, force_branch=False):
    if depth == 0 or (not force_branch and rng.random() >= .7):
        return rng.randrange(5)
    return (rng.choice(('ADD', 'MUL')), expression(rng, depth-1), expression(rng, depth-1))


def shape(e):
    return 'L' if isinstance(e, int) else ('A' if e[0]=='ADD' else 'M')+'('+shape(e[1])+','+shape(e[2])+')'


def evaluate(e):
    if isinstance(e, int):
        return e
    a, b = evaluate(e[1]), evaluate(e[2])
    return (a+b if e[0]=='ADD' else a*b) % 5


def serialize(e):
    return [str(e)] if isinstance(e, int) else [e[0]]+serialize(e[1])+serialize(e[2])


def redigit(e, rng):
    return rng.randrange(5) if isinstance(e, int) else (e[0], redigit(e[1],rng), redigit(e[2],rng))


def digest(tokens):
    return hashlib.sha256(bytes(tokens)).hexdigest()


class Generator:
    def __init__(self, split, seed):
        self.split = split
        self.rng = random.Random(seed)
        self.stats = Counter()
        self.seen = set()

    def world(self, capacity, relational, label, forbidden=frozenset(), pairs=False):
        rng = self.rng
        n = 4 if capacity == 128 else 8
        depth = 2 if capacity == 128 else 3
        for _ in range(100000):
            self.stats['attempts'] += 1
            ids = rng.sample(range(16), n)
            exprs = [expression(rng, depth, True) if relational else rng.randrange(5) for _ in range(n)]
            target = rng.randrange(n)
            if evaluate(exprs[target]) != label:
                self.stats['label_rejects'] += 1
                continue
            bin_id = int(hashlib.sha256(shape(exprs[target]).encode()).hexdigest(),16) % 10
            if relational and not ((bin_id < 8 and self.split=='train') or
                                   (bin_id == 8 and self.split=='validation') or
                                   (bin_id == 9 and self.split=='test')):
                self.stats['shape_rejects'] += 1
                continue
            order = rng.sample(range(n), n)
            noise = rng.randrange(8)

            def pack(es):
                text = ['BOS']+['NOISE']*noise
                for i in order:
                    text += ['REC', 'I'+str(ids[i])]+serialize(es[i])+['END']
                text += ['ASK', 'I'+str(ids[target]), 'EQ']
                if len(text)>capacity:
                    return None
                return [VOCAB[t] for t in text]+[0]*(capacity-len(text))

            tokens = pack(exprs)
            if tokens is None:
                self.stats['capacity_rejects'] += 1
                continue
            key = digest(tokens)
            if key in self.seen or key in forbidden:
                self.stats['duplicate_rejects'] += 1
                continue
            self.seen.add(key)
            self.stats['accepted'] += 1
            out = {'tokens': tokens, 'label': VOCAB[str(label)], 'shape': shape(exprs[target]),
                   'target_id':ids[target], 'target_position':order.index(target), 'hash':key}
            if pairs:
                changed = list(exprs)
                for _ in range(10000):
                    changed[target] = redigit(exprs[target],rng)
                    if evaluate(changed[target]) != label:
                        break
                else:
                    raise RuntimeError('Counterfactual generation failed')
                out['counterfactual_tokens'] = pack(changed)
                out['counterfactual_label'] = VOCAB[str(evaluate(changed[target]))]
                changed = list(exprs)
                other = (target+1)%n
                changed[other] = redigit(exprs[other],rng)
                out['distractor_tokens'] = pack(changed)
            return out
        raise RuntimeError('Empty or inaccessible shape/label split; do not silently move examples')

    def batch(self, capacity, relational, size, offset=0, forbidden=frozenset(), pairs=False):
        worlds = [self.world(capacity,relational,(offset+i)%5,forbidden,pairs) for i in range(size)]
        return torch.tensor([w['tokens'] for w in worlds]), torch.tensor([w['label'] for w in worlds]), worlds
