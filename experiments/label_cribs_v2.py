"""Label cribs, round two: pairs from voynich.nu, labels found by Petersen fragment number.

    python -m experiments.label_cribs_v2 target     # once, after the protocol is committed

A fragment's label is every plant-label locus (type Lf) whose `<!N>` comment in the ZL file carries
the fragment's number. Chance is measured on the other non-reserved herbal pages of the matched
page's Currier language. Round one's file stays frozen.
"""
import json
import re
import subprocess
import sys

from experiments.label_cribs import ROOT, hit, rate, tail, tokens
from voynich.data import normalise, read_ivtff

OUT = ROOT / 'experiments/label-cribs-v2'
# fragment number, herbal page, grade, set
PAIRS = [(240, 'f19r', 'same', 'fresh'),
         (80, 'f51r', 'similar', 'fresh'), (94, 'f96v', 'similar', 'fresh'), (95, 'f44r', 'similar', 'fresh'),
         (116, 'f96v', 'similar', 'fresh'), (133, 'f13v', 'similar', 'fresh'), (136, 'f90v2', 'similar', 'fresh'),
         (225, 'f36r', 'similar', 'fresh'), (113, 'f55r', 'compare', 'fresh'),
         (110, 'f90v1', 'compare', 'seen'), (212, 'f18v', 'same', 'seen'), (213, 'f23r', 'same', 'seen')]


def load():
    pages = {p['page']: p for p in json.loads((ROOT / 'artifacts/data/zl/documents.json').read_text())}
    herbal = {name: (p['currier'], set(tokens(p['text']))) for name, p in pages.items()
              if p['split'] != 'test' and p['section'] == 'herbal'}
    labels = {}
    for line in read_ivtff(ROOT / 'artifacts/sources/ZL3b-n.txt')['lines']:
        page = pages.get(line['page'])
        number = re.match(r'<!(\d+)[a-z]?>', line['raw'])
        if (page and page['split'] != 'test' and page['section'] == 'pharmaceutical'
                and line['kind'] == 'L' and line['subtype'] == 'f' and number):
            labels.setdefault(int(number[1]), []).extend(tokens(normalise(line['raw'])))
    return herbal, labels


def target():
    if (OUT / 'results.json').exists():
        sys.exit('results.json exists; the pairs are scored once')
    for path in ('experiments/label-cribs-v2/PROTOCOL.md', 'experiments/label_cribs_v2.py'):
        if subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', path], cwd=ROOT).returncode or \
                subprocess.run(['git', 'ls-files', '--error-unmatch', path], cwd=ROOT,
                               capture_output=True).returncode:
            sys.exit(f'{path} must be committed unchanged before scoring')
    herbal, labels = load()
    rows = []
    for number, page, grade, group in PAIRS:
        words, (currier, vocabulary) = labels[number], herbal[page]
        same = {name: v for name, (c, v) in herbal.items() if c == currier}
        rows.append(dict(fragment=number, herbal=page, currier=currier, grade=grade, set=group,
                         label='.'.join(words), exact=hit(words, vocabulary, False), near=hit(words, vocabulary, True),
                         exact_chance=rate(words, same, False, skip=(page,)),
                         near_chance=rate(words, same, True, skip=(page,))))
    result = dict(pairs=rows)
    for name, keep in (('fresh', ('fresh',)), ('all', ('fresh', 'seen'))):
        chosen = [r for r in rows if r['set'] in keep]
        for kind in ('exact', 'near'):
            hits = sum(r[kind] for r in chosen)
            result[f'{name}_{kind}'] = dict(pairs=len(chosen), hits=hits,
                                            p=tail([r[f'{kind}_chance'] for r in chosen], hits))
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    dict(target=target)[sys.argv[1]]()
