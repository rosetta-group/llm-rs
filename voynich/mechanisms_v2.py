"""Round three of the mechanism tournament: one wider copying family, and line edges in the decision.

Everything not redefined here is `voynich.mechanisms`, whose file stays frozen.

`copying` replaces `self_citation`. It differs in two ways:
    shared pool   a word can be copied from anywhere earlier in the text with probability up to
                  0.95 (was 0.6), so a page need not reuse its own words much;
    line edges    the first and last word of a line are written with a mark, at rates drawn per
                  text; marks are added when the word is written and are not copied onward.
"""
import random

from voynich.mechanisms import *            # noqa: F401,F403
from voynich import mechanisms as _v1
from voynich.mechanisms import Grammar, alter

CLASSES = ('natural', 'naibbe', 'copying', 'grille')
FEATURES = _v1.FEATURES + _v1.LINE_FEATURES      # line-position gains now enter the decision
LINE_FEATURES = ()
FIRST_MARKS = ('p', 't', 's', 'd', 'y', 'q', 'o', 'k', 'f')
LAST_MARKS = ('m', 'am', 'g', 'y', 'dy', 'l', 'n', 'r')


def _marks(table, rng):
    items = rng.sample(table, rng.randint(1, 4))
    return items, [(i + 1) ** -1.0 for i in range(len(items))]


def copying(shape, rng):
    grammar = Grammar(rng)
    p_new, p_alter = rng.uniform(.005, .3), rng.uniform(.05, .9)
    p_above, p_far = rng.uniform(.02, .8), rng.uniform(0., .95)
    window, carry = rng.randint(10, 200), rng.uniform(.3, 1.)
    edge_first = rng.uniform(0., .8) if rng.random() < .75 else 0.
    edge_last = rng.uniform(0., .8) if rng.random() < .75 else 0.
    first_marks, last_marks = _marks(FIRST_MARKS, rng), _marks(LAST_MARKS, rng)
    params = dict(p_new=p_new, p_alter=p_alter, p_above=p_above, p_far=p_far, window=window, carry=carry,
                  edge_first=edge_first, edge_last=edge_last)
    pages, previous_page, pool = [], [], []
    for page_shape in shape:
        written, base, recent = [], [], (previous_page[-window:] if rng.random() < carry else [])
        for n in page_shape:
            line, plain = [], []
            for j in range(n):
                above = base[-1] if base else []
                if rng.random() < p_new or not (above or recent or pool):
                    w = grammar.word(rng)
                else:
                    if pool and rng.random() < p_far:
                        w = rng.choice(pool)
                    elif above and rng.random() < p_above:
                        w = above[min(max(j + rng.randint(-2, 2), 0), len(above) - 1)]
                    elif recent:
                        w = rng.choice(recent[-window:])
                    else:
                        w = rng.choice(above or pool)
                    if rng.random() < p_alter:
                        w = alter(w, rng, grammar)
                plain.append(w); recent.append(w); pool.append(w)
                if j == 0 and rng.random() < edge_first:
                    w = rng.choices(*first_marks)[0] + w
                elif j == n - 1 and n > 1 and rng.random() < edge_last:
                    w = w + rng.choices(*last_marks)[0]
                line.append(w)
            written.append(line); base.append(plain)
        pages.append(written); previous_page = [w for l in base for w in l]
    return pages, params


def simulate(name, shape, seed, sentences=None, vendor=None):
    if name == 'copying':
        return copying(shape, random.Random(f'{name}|{seed}'))
    return _v1.simulate(name, shape, seed, sentences, vendor)
