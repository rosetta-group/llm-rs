"""Label cribs: does the label beside a small plant recur on the herbal page drawing the same plant?

    python -m experiments.label_cribs develop    # chance rates from labels with no known match
    python -m experiments.label_cribs target     # the matched pairs, once, after the protocol is committed

Pairs are from Stolfi, "Repeated plant drawings" (Notes/091). Reserved pages are never read.
"""
import json
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

from voynich.data import normalise, read_ivtff

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/label-cribs'
SEPARATORS = re.compile('[.,\n\x1c\x1d]')
# herbal page, label locus, Stolfi's match grade and position (row:plant on the pharmaceutical page)
PAIRS = [('f18v', 'f102r2.21', 'good', '3:1'), ('f23r', 'f102r2.22', 'good', '3:2'),
         ('f19r', 'f102v1.18', 'good', '2:3'),
         ('f51r', 'f99r.33', 'poor', '3:1'), ('f90v1', 'f99v.27', 'poor', '3:2')]
UNUSABLE = [('f1v', 'f102r1 3:2', 'plant has no label'), ('f37v', 'f102r1 3:1', 'plant has no label'),
            ('f32v', 'f102r2 1:2', 'plant has no label'), ('f47v', 'f102r2 1:1', 'plant has no label'),
            ('f48r', 'f89v3 3:4', 'herbal page is reserved'), ('f48v', 'f89v3 1:5', 'herbal page is reserved')]


def tokens(text):
    return [t for t in SEPARATORS.split(text) if t and '?' not in t]


def within_one(a, b):
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] if len(a) == len(b) else a[i:] == b[i + 1:]


def load():
    pages = {p['page']: p for p in json.loads((ROOT / 'artifacts/data/zl/documents.json').read_text())}
    herbal = {name: set(tokens(p['text'])) for name, p in pages.items()
              if p['split'] != 'test' and p['section'] == 'herbal' and p['currier'] == 'A'}
    labels = {}
    for line in read_ivtff(ROOT / 'artifacts/sources/ZL3b-n.txt')['lines']:
        page = pages.get(line['page'])
        if (page and page['split'] != 'test' and page['section'] == 'pharmaceutical'
                and line['kind'] == 'L' and line['subtype'] == 'f'):
            words = tokens(normalise(line['raw']))
            if words:
                labels[line['id']] = words
    return herbal, labels


def hit(words, vocabulary, near):
    return any(within_one(w, v) if near else w == v for w in words for v in vocabulary)


def rate(words, herbal, near, skip=()):
    pages = [v for name, v in herbal.items() if name not in skip]
    return (sum(hit(words, v, near) for v in pages) + 1) / (len(pages) + 1)    # add one: never zero


def tail(rates, observed):
    """Chance of at least `observed` hits when pair i hits with probability rates[i]."""
    total = 0.
    for outcome in product((0, 1), repeat=len(rates)):
        if sum(outcome) >= observed:
            p = 1.
            for o, r in zip(outcome, rates):
                p *= r if o else 1 - r
            total += p
    return total


def develop():
    herbal, labels = load()
    matched = {locus for _, locus, _, _ in PAIRS}
    rest = {k: v for k, v in labels.items() if k not in matched}
    result = dict(herbal_pages=len(herbal), plant_labels=len(labels), unmatched_labels=len(rest))
    for near in (False, True):
        rates = sorted(rate(w, herbal, near) for w in rest.values())
        result['near' if near else 'exact'] = dict(
            mean=sum(rates) / len(rates), median=rates[len(rates) // 2], maximum=rates[-1],
            labels_never_found=sum(r == 0 for r in rates))
    OUT.mkdir(exist_ok=True)
    (OUT / 'development.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def target():
    if (OUT / 'results.json').exists():
        sys.exit('results.json exists; the pairs are scored once')
    for path in ('experiments/label-cribs/PROTOCOL.md', 'experiments/label_cribs.py'):
        if subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', path], cwd=ROOT).returncode or \
                subprocess.run(['git', 'ls-files', '--error-unmatch', path], cwd=ROOT,
                               capture_output=True).returncode:
            sys.exit(f'{path} must be committed unchanged before scoring')
    herbal, labels = load()
    rows = []
    for page, locus, grade, position in PAIRS:
        words = labels[locus]
        rows.append(dict(herbal=page, label_locus=locus, grade=grade, position=position, label='.'.join(words),
                         exact=hit(words, herbal[page], False), near=hit(words, herbal[page], True),
                         exact_chance=rate(words, herbal, False, skip=(page,)),
                         near_chance=rate(words, herbal, True, skip=(page,))))
    result = dict(pairs=rows, unusable=UNUSABLE)
    for name, keep in (('good', ('good',)), ('all', ('good', 'poor'))):
        chosen = [r for r in rows if r['grade'] in keep]
        for kind in ('exact', 'near'):
            hits = sum(r[kind] for r in chosen)
            result[f'{name}_{kind}'] = dict(pairs=len(chosen), hits=hits,
                                            p=tail([r[f'{kind}_chance'] for r in chosen], hits))
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    dict(develop=develop, target=target)[sys.argv[1]]()
