"""Words tied to the start or end of a line, and whether they occur elsewhere.

    python -m experiments.line_edges

Exploratory, non-reserved pages only (the six spent stars B pages are excluded too). A line's
first word is counted only on lines that do not open a paragraph; paragraph openers are reported
apart, because they carry the large gallows letters.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/line-edges'
SEPARATORS = re.compile(r'[.,\x1c\x1d]+')
MIN_COUNT, FDR = 8, .01


def lines():
    """Yield (currier, paragraph_first, [words]) with unreadable words kept as None in place."""
    for page in json.loads((ROOT / 'artifacts/data/zl/documents.json').read_text()):
        if page['split'] == 'test' or page['currier'] not in 'AB':
            continue
        for paragraph in page['text'].split('\n\n'):
            for i, line in enumerate(l for l in paragraph.split('\n') if l.strip()):
                words = [None if '?' in w else w for w in SEPARATORS.split(line) if w]
                if words:
                    yield page['currier'], i == 0, words


def binomial_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k == 0:
        return 1.
    terms = [math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                      + j * math.log(p) + (n - j) * math.log(1 - p)) for j in range(k, n + 1)]
    return min(1., sum(terms))


def benjamini(pvalues, q):
    ranked = sorted(pvalues.items(), key=lambda kv: kv[1])
    keep, m = set(), len(ranked)
    for i, (key, p) in enumerate(ranked, 1):
        if p <= q * i / m:
            keep = {k for k, _ in ranked[:i]}
    return keep


def analyse(currier):
    count = defaultdict(Counter)          # word -> position -> tokens
    for c, opener, words in lines():
        if currier != 'all' and c != currier:
            continue
        n = len(words)
        for j, w in enumerate(words):
            if w is None:
                continue
            if j == 0:
                position = 'paragraph_first' if opener else 'first'
            elif j == n - 1:
                position = 'last'
            else:
                position = 'middle'
            count[w][position] += 1
    totals = Counter()
    for c in count.values():
        totals.update(c)
    middle_vocabulary = {w for w, c in count.items() if c['middle']}
    result = dict(tokens=dict(totals), words={})
    for edge, cut in (('first', lambda w: w[1:]), ('last', lambda w: w[:-1])):
        base = totals[edge] / (totals[edge] + totals['middle'])
        pvalues = {w: binomial_tail(c[edge], c[edge] + c['middle'], base)
                   for w, c in count.items() if c[edge] + c['middle'] >= MIN_COUNT}
        tied = benjamini(pvalues, FDR)
        rows = []
        for w in sorted(tied, key=lambda w: -count[w][edge]):
            c = count[w]
            rows.append(dict(word=w, at_edge=c[edge], middle=c['middle'],
                             elsewhere=sum(v for k, v in c.items() if k != edge),
                             edge_share=round(c[edge] / (c[edge] + c['middle']), 3),
                             stem=cut(w), stem_in_middle=count[cut(w)]['middle'] if cut(w) else 0,
                             p=pvalues[w]))
        # baseline: how often does cutting one letter from an ordinary middle word leave a middle word?
        ordinary = [w for w, c in count.items() if c['middle'] >= MIN_COUNT and w not in tied]
        stem_rate = sum(cut(w) in middle_vocabulary for w in ordinary) / len(ordinary)
        edge_tokens = sum(r['at_edge'] for r in rows)
        result['words'][edge] = dict(
            base_rate=round(base, 4), tested=len(pvalues), tied=len(rows),
            tied_share_of_edge_tokens=round(edge_tokens / totals[edge], 3),
            share_of_their_tokens_elsewhere=round(sum(r['elsewhere'] for r in rows)
                                                  / max(1, sum(r['elsewhere'] + r['at_edge'] for r in rows)), 3),
            only_at_edge=[r['word'] for r in rows if r['elsewhere'] == 0],
            stem_found_in_middle=round(sum(r['stem'] in middle_vocabulary for r in rows) / max(1, len(rows)), 3),
            stem_baseline=round(stem_rate, 3), rows=rows)
    return result


def main():
    out = {c: analyse(c) for c in ('A', 'B', 'all')}
    OUT.mkdir(exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(out, indent=1) + '\n')
    for c, r in out.items():
        print(f'== Currier {c}', r['tokens'])
        for edge, x in r['words'].items():
            print(f"  {edge}: base {x['base_rate']}, {x['tied']} of {x['tested']} words tied, "
                  f"{x['tied_share_of_edge_tokens']} of edge tokens; their tokens elsewhere "
                  f"{x['share_of_their_tokens_elsewhere']}; only at edge {len(x['only_at_edge'])}; "
                  f"stem in middle {x['stem_found_in_middle']} vs baseline {x['stem_baseline']}")
            for row in x['rows'][:15]:
                print(f"    {row['word']:12s} edge {row['at_edge']:4d} mid {row['middle']:4d} share {row['edge_share']:.2f}"
                      f"  stem {row['stem']:10s} mid {row['stem_in_middle']}")


if __name__ == '__main__':
    main()
