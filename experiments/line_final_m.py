"""Which ending does line-final -m stand in for?

    python -m experiments.line_final_m

Exploratory, non-reserved pages only. Words ending in a + {m, l, r, n, in, iin, iiin} are split into
stem + ending (`otam` = `ot` + `am`). Lines of at least three words; the line's last word is compared
with its middle words. Two checks:
    endings   at the line end, which endings lose the tokens that -am gains?
    stems     do line-final -am words carry the same stems as a-words in the middle of a line?
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

from experiments.line_edges import lines

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/line-edges'
FAMILY = re.compile(r'^(.*?)a(m|l|r|n|in|iin|iiin)$')
ENDINGS = ('m', 'l', 'r', 'n', 'in', 'iin', 'iiin')


def tokens(currier):
    end, middle = [], []
    for c, _, words in lines():
        if c != currier or len(words) < 3:
            continue
        for j, w in enumerate(words):
            match = w and FAMILY.match(w)
            if match and j == len(words) - 1:
                end.append(match.groups())
            elif match and j > 0:
                middle.append(match.groups())
    return end, middle


def distance(a, b):
    keys = set(a) | set(b)
    ta, tb = sum(a.values()), sum(b.values())
    return sum(abs(a[k] / ta - b[k] / tb) for k in keys) / 2


def analyse(currier, draws=2000):
    end, middle = tokens(currier)
    e_end, e_mid = Counter(e for _, e in end), Counter(e for _, e in middle)
    n_end, n_mid = len(end), len(middle)
    endings = {e: dict(middle=e_mid[e], end=e_end[e], expected_end=round(n_end * e_mid[e] / n_mid, 1),
                       change=round(e_end[e] - n_end * e_mid[e] / n_mid, 1)) for e in ENDINGS}
    # Stems: -am at the end against a-words in the middle; null = same-size draws of middle a-words.
    am = Counter(s for s, e in end if e == 'm')
    other_end = Counter(s for s, e in end if e != 'm')
    mid_stems = Counter(s for s, _ in middle)
    rng = random.Random(0)
    pool = [s for s, _ in middle]
    null = [distance(Counter(rng.choices(pool, k=sum(am.values()))), mid_stems) for _ in range(draws)]
    observed = distance(am, mid_stems)
    by_stem = []
    for stem, k in am.most_common(10):
        mid_forms = Counter(e for s, e in middle if s == stem)
        by_stem.append(dict(stem=stem, am_at_end=k, middle_forms={'a' + e: v for e, v in mid_forms.most_common()},
                            other_end_forms={'a' + e: v for e, v in Counter(e for s, e in end if s == stem and e != 'm').most_common()}))
    return dict(end_tokens=n_end, middle_tokens=n_mid, endings=endings,
                stems=dict(am_tokens=sum(am.values()), distance_to_middle=round(observed, 3),
                           null_median=round(sorted(null)[draws // 2], 3),
                           null_p=round(sum(d >= observed for d in null) / draws, 4),
                           other_end_distance_to_middle=round(distance(other_end, mid_stems), 3)),
                by_stem=by_stem)


def main():
    out = {c: analyse(c) for c in 'AB'}
    (OUT / 'final-m.json').write_text(json.dumps(out, indent=1) + '\n')
    for c, r in out.items():
        print(f'== Currier {c}: {r["end_tokens"]} line-final, {r["middle_tokens"]} mid-line a-words')
        for e, x in r['endings'].items():
            print(f"   -a{e:5s} middle {x['middle']:5d}  end {x['end']:4d}  expected {x['expected_end']:6.1f}  change {x['change']:+.1f}")
        print('   stems', r['stems'])
        for s in r['by_stem']:
            print('   ', s)


if __name__ == '__main__':
    main()
