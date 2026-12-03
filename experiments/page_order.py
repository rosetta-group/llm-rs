"""Word frequency along the manuscript in folio order, and the first and last words of the text.

    .venv/bin/python -m experiments.page_order

Exploratory, not pre-registered. Reserved pages (split == 'test') are never read: they are kept
as gaps in the page order and left out of every count. Order: current binding, folio number, then
recto before verso, then foldout panel number; the Rosettes foldout (fRos) sits between f85r2 and
the f86v panels. No reordering for suspected misbinding is applied.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from voynich.data import normalise, read_ivtff

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/page-order'
SEPARATORS = re.compile(r'[.,\x1c\x1d\n]+')
WINDOW, TOP, MIN_TREND_COUNT, MIN_GROUP_PAGES, FDR, PERMUTATIONS = 7, 30, 40, 8, .05, 20000
SHUFFLES = 1000
FAMILIES = {
    'daiin': lambda w: w == 'daiin', 'chedy': lambda w: w == 'chedy',
    'qokeedy': lambda w: w == 'qokeedy', 'ol': lambda w: w == 'ol', 'aiin': lambda w: w == 'aiin',
    'shedy': lambda w: w == 'shedy', 'qok-': lambda w: w.startswith('qok'),
    '-edy': lambda w: w.endswith('edy'), '-aiin': lambda w: w.endswith('aiin'),
    'ch-': lambda w: w.startswith('ch'),
}
SECTION_COLOURS = dict(text='#bbbbbb', herbal='#4c9a2a', astronomical='#e3a21a',
                       cosmological='#d2691e', balneological='#2a7ab0', pharmaceutical='#8e44ad',
                       stars='#c0392b', zodiac='#f1c40f')
rng = np.random.default_rng(42)


def order_key(page):
    if page == 'fRos':
        return (85, 2, 0)
    folio, side, panel = re.fullmatch(r'f(\d+)([rv])(\d*)', page).groups()
    return (int(folio), 'rv'.index(side), int(panel or 0))


def matcher(name):
    return FAMILIES.get(name, lambda w: w == name)


def tokens(text):
    return [w for w in SEPARATORS.split(text) if w and '?' not in w]


def load_pages():
    """All pages in order; reserved pages keep their place but carry no text."""
    pages = sorted(json.loads((ROOT / 'artifacts/data/zl/documents.json').read_text()),
                   key=lambda p: order_key(p['page']))
    out = []
    for p in pages:
        reserved = p['split'] == 'test'
        out.append(dict(page=p['page'], section=p['section'], currier=p['currier'],
                        hand=p['hand'], reserved=reserved,
                        words=[] if reserved else tokens(p['text'])))
    return out


def smoothed(counts, sizes, runs):
    """Token-weighted rolling rate inside each run of same section and language; NaN on gaps."""
    rate = np.full(len(counts), np.nan)
    half = WINDOW // 2
    for start, end in runs:
        for i in range(start, end):
            lo, hi = max(start, i - half), min(end, i + half + 1)
            n = sizes[lo:hi].sum()
            if sizes[i] > 0 and n > 0:
                rate[i] = counts[lo:hi].sum() / n
    return rate


def weighted_r2(rate, n, groups, slope_groups=None, position=None):
    """Share of token-weighted variance of the page rate explained by group means (+ slopes)."""
    mean = (rate * n).sum() / n.sum()
    total = (n * (rate - mean) ** 2).sum()
    fitted = np.empty_like(rate)
    for g in set(groups):
        m = groups == g
        w, y = n[m], rate[m]
        if slope_groups is not None and m.sum() >= 3:
            x = position[m]
            X = np.stack([np.ones_like(x), x], 1)
            beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
            fitted[m] = X @ beta
        else:
            fitted[m] = (w * y).sum() / w.sum()
    return 1 - (n * (rate - fitted) ** 2).sum() / total, total, fitted


def spearman_perm(x, y):
    """Spearman rho and two-sided permutation p-value (ties averaged)."""
    def rank(v):
        order = v.argsort(kind='stable')
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for value in np.unique(v):
            m = v == value
            r[m] = r[m].mean()
        return r
    rx, ry = rank(x), rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if denom == 0:
        return 0., 1.
    rho = (rx * ry).sum() / denom
    perms = np.array([rng.permutation(ry) for _ in range(PERMUTATIONS)])
    null = perms @ rx / denom
    p = ((np.abs(null) >= abs(rho) - 1e-12).sum() + 1) / (PERMUTATIONS + 1)
    return float(rho), float(p)


def bh(pvalues):
    p = np.asarray(pvalues)
    order = p.argsort()
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1)
    return out


def frequency_along_pages(pages):
    present = [p for p in pages if not p['reserved']]
    total = Counter(w for p in present for w in p['words'])
    top = [w for w, _ in total.most_common(TOP)]
    sizes = np.array([len(p['words']) for p in pages])
    block = [f"{p['section']} {p['currier']}" for p in pages]
    runs, start = [], 0
    for i in range(1, len(pages) + 1):
        if i == len(pages) or block[i] != block[start]:
            runs.append((start, i))
            start = i
    series = {}
    for name in top + list(FAMILIES):
        match = matcher(name)
        counts = np.array([sum(map(match, p['words'])) for p in pages], float)
        series[name] = counts
    return total, top, sizes, runs, series


def variance_table(pages, sizes, series):
    keep = np.array([not p['reserved'] and len(p['words']) > 0 for p in pages])
    n = sizes[keep].astype(float)
    lang = np.array([p['currier'] for p in pages])[keep]
    sec_lang = np.array([f"{p['section']}|{p['currier']}" for p in pages])[keep]
    sec_lang_hand = np.array([f"{p['section']}|{p['currier']}|{p['hand']}" for p in pages])[keep]
    position = np.zeros(keep.sum())
    for g in set(sec_lang_hand):
        idx = np.flatnonzero(sec_lang_hand == g)
        position[idx] = np.linspace(0, 1, len(idx)) if len(idx) > 1 else 0
    table = {}
    for name, counts in series.items():
        rate = counts[keep] / n
        r2_lang, total, _ = weighted_r2(rate, n, lang)
        r2_sec, _, _ = weighted_r2(rate, n, sec_lang)
        r2_hand, _, fitted = weighted_r2(rate, n, sec_lang_hand)
        r2_pos, _, _ = weighted_r2(rate, n, sec_lang_hand, slope_groups=True, position=position)
        noise = (fitted * (1 - fitted)).sum() / total  # expected binomial scatter, token weighted
        null = []
        for _ in range(SHUFFLES):  # page order shuffled inside each section-language-hand group
            shuffled = position.copy()
            for g in set(sec_lang_hand):
                idx = np.flatnonzero(sec_lang_hand == g)
                shuffled[idx] = rng.permutation(position[idx])
            null.append(weighted_r2(rate, n, sec_lang_hand, slope_groups=True, position=shuffled)[0]
                        - r2_hand)
        null = np.array(null)
        table[name] = dict(count=int(counts[keep].sum()), rate=float(counts[keep].sum() / n.sum()),
                           r2_language=round(r2_lang, 3), r2_section_language=round(r2_sec, 3),
                           r2_section_language_hand=round(r2_hand, 3),
                           r2_added_by_position=round(r2_pos - r2_hand, 3),
                           r2_position_shuffled_mean=round(float(null.mean()), 3),
                           position_p=round(float(((null >= r2_pos - r2_hand).sum() + 1) / (SHUFFLES + 1)), 4),
                           binomial_noise_share=round(min(noise, 1.), 3))
    return table


def trend_tests(pages, total, sizes):
    present = [i for i, p in enumerate(pages) if not p['reserved'] and p['words']]
    groups = defaultdict(list)
    for i in present:
        p = pages[i]
        groups[(p['section'], p['currier'], p['hand'])].append(i)
    words = [w for w, c in total.items() if c >= MIN_TREND_COUNT]
    families = list(FAMILIES)
    tests = []
    for key, idx in sorted(groups.items()):
        if len(idx) < MIN_GROUP_PAGES:
            continue
        n = sizes[idx].astype(float)
        x = np.arange(len(idx), dtype=float)
        group_words = Counter(w for i in idx for w in pages[i]['words'])
        for name in words + families:
            if name in families and name in words:
                continue  # exact-word families are already tested as words
            match = matcher(name)
            counts = np.array([sum(map(match, pages[i]['words'])) for i in idx], float)
            if counts.sum() < 10:
                continue
            rho, p = spearman_perm(x, counts / n)
            tests.append(dict(word=name, section=key[0], currier=key[1], hand=key[2],
                              pages=len(idx), count=int(counts.sum()),
                              first_page=pages[idx[0]]['page'], last_page=pages[idx[-1]]['page'],
                              rate_first_third=float(counts[:len(idx) // 3].sum() / n[:len(idx) // 3].sum()),
                              rate_last_third=float(counts[-(len(idx) // 3):].sum() / n[-(len(idx) // 3):].sum()),
                              rho=round(rho, 3), p=p))
    q = bh([t['p'] for t in tests])
    for t, value in zip(tests, q):
        t['q'] = float(value)
    return tests, {f'{k[0]} {k[1]} hand {k[2]}': len(v) for k, v in sorted(groups.items())}


def figures(pages, sizes, runs, series, top):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    x = np.arange(len(pages))
    reserved = np.array([p['reserved'] for p in pages])

    def strips(ax_sec, ax_lang):
        for i, p in enumerate(pages):
            ax_sec.axvspan(i - .5, i + .5, color=SECTION_COLOURS.get(p['section'], '#888'), lw=0)
            colour = {'A': '#333333', 'B': '#dddddd'}.get(p['currier'], '#ffffff')
            ax_lang.axvspan(i - .5, i + .5, color='white' if p['reserved'] else colour, lw=0)
            if p['reserved']:
                ax_lang.axvspan(i - .5, i + .5, color='none', hatch='////', ec='#c0392b', lw=0)
        for ax in (ax_sec, ax_lang):
            ax.set_yticks([]), ax.set_xlim(-.5, len(pages) - .5)
            ax.tick_params(labelbottom=False, bottom=False)
        ax_sec.set_ylabel('section', rotation=0, ha='right', va='center', fontsize=8)
        ax_lang.set_ylabel('Currier', rotation=0, ha='right', va='center', fontsize=8)

    folios = [order_key(p['page'])[0] for p in pages]
    ticks = [i for i in range(len(pages)) if i == 0 or i == len(pages) - 1 or
             (folios[i] != folios[i - 1] and folios[i] % 10 == 0)]
    legend = [Patch(color=c, label=s) for s, c in SECTION_COLOURS.items()
              if any(p['section'] == s for p in pages)]
    legend += [Patch(color='#333333', label='Currier A'), Patch(color='#dddddd', label='Currier B'),
               Patch(facecolor='white', edgecolor='#c0392b', hatch='////', label='reserved (gap)')]

    # Figure 1: heat map of the top words, smoothed rate relative to the word's overall rate.
    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[.35, .35, 12], hspace=.05)
    ax_sec, ax_lang, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    strips(ax_sec, ax_lang)
    present = ~reserved
    matrix = []
    for w in top:
        overall = series[w][present].sum() / sizes[present].sum()
        rate = smoothed(series[w], sizes, runs)
        matrix.append(np.log2((rate + 1e-4) / overall))
    image = np.ma.masked_invalid(np.array(matrix))
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('white')
    im = ax.imshow(image, aspect='auto', cmap=cmap, vmin=-3, vmax=3, interpolation='nearest')
    ax.set_yticks(range(len(top)), [f'{w} ({int(series[w][present].sum())})' for w in top], fontsize=8)
    ax.set_xticks(ticks, [pages[i]['page'] for i in ticks], rotation=90, fontsize=8)
    ax.set_xlabel('page in folio order (current binding); white columns are reserved pages')
    fig.colorbar(im, ax=ax, fraction=.02, pad=.01, label='log2(smoothed rate / overall rate)')
    ax_sec.legend(handles=legend, ncol=len(legend), fontsize=7, loc='lower left',
                  bbox_to_anchor=(0, 1.05), frameon=False)
    ax_sec.set_title(f'Top {TOP} words: rate along the manuscript ({WINDOW}-page window inside each '
                     'run of one section and language)', fontsize=10, pad=22)
    fig.savefig(OUT / 'top-words-heatmap.png', dpi=130, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: word families as lines with page dots.
    names = list(FAMILIES)
    fig = plt.figure(figsize=(14, 2.0 * len(names) / 2 + 1.5))
    gs = fig.add_gridspec(len(names) // 2 + 1, 2, height_ratios=[.5] + [3] * (len(names) // 2),
                          hspace=.35, wspace=.12)
    for col in range(2):
        sub = gs[0, col].subgridspec(2, 1, hspace=0)
        strips(fig.add_subplot(sub[0]), fig.add_subplot(sub[1]))
    for k, name in enumerate(names):
        ax = fig.add_subplot(gs[1 + k // 2, k % 2])
        raw = np.where(sizes > 0, series[name] / np.maximum(sizes, 1), np.nan)
        raw[reserved] = np.nan
        ax.scatter(x, 100 * raw, s=4, color='#999999', lw=0)
        ax.plot(x, 100 * smoothed(series[name], sizes, runs), color='#1f4e79', lw=1.3)
        for start, end in runs:
            ax.axvline(start - .5, color='#dddddd', lw=.6, zorder=0)
        ax.set_xlim(-.5, len(pages) - .5)
        ax.set_title(f'{name}  ({int(series[name][~reserved].sum())} tokens)', fontsize=9, loc='left')
        ax.set_ylabel('% of tokens', fontsize=8)
        ax.tick_params(labelsize=7)
        if k // 2 == len(names) // 2 - 1:
            ax.set_xticks(ticks, [pages[i]['page'] for i in ticks], rotation=90, fontsize=7)
        else:
            ax.set_xticks(ticks, [])
    fig.suptitle('Word families along the manuscript: page rate (dots) and smoothed rate (line); '
                 'thin lines mark section or language changes', fontsize=10, y=.995)
    fig.savefig(OUT / 'families-lines.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


def edge_words(total_by_page):
    """First and last words of the text from the raw transcription, with readings kept."""
    corpus = read_ivtff(ROOT / 'artifacts/sources/ZL3b-n.txt')
    by_page = defaultdict(list)
    for line in corpus['lines']:
        by_page[line['page']].append(line)

    def words_of(lines):
        out = []
        for line in lines:
            first = [w for w in normalise(line['raw'], 'separate', 'first').split('.') if w]
            last = [w for w in normalise(line['raw'], 'separate', 'last').split('.') if w]
            for a, b in zip(first, last):
                out.append(dict(locus=line['id'], kind=line['kind'], word=a,
                                alternative=b if b != a else None))
        return out

    def elsewhere(word, page):
        return sum(c[word] for p, c in total_by_page.items() if p != page)

    def with_counts(rows, page):
        for r in rows:
            r['elsewhere'] = elsewhere(r['word'], page) if '?' not in r['word'] else None
            if r['alternative']:
                r['elsewhere_alternative'] = elsewhere(r['alternative'], page)
        return rows

    first_page = by_page['f1r']
    text_lines = [l for l in by_page['f116r'] if l['kind'] == 'P']
    head = with_counts(words_of([l for l in first_page if l['kind'] == 'P'])[:12], 'f1r')
    tail = with_counts(words_of(text_lines)[-12:], 'f116r')
    margin = with_counts(words_of(by_page['f116v']), 'f116v')
    raw_f116v = [dict(locus=l['id'], raw=l['raw']) for l in by_page['f116v']]
    return dict(first=head, last_paragraph_text=tail, f116v=margin, f116v_raw=raw_f116v,
                f1r_paragraph_ends=[dict(locus=l['id'], raw=l['raw']) for l in first_page
                                    if l['subtype'] == 't'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pages = load_pages()
    total, top, sizes, runs, series = frequency_along_pages(pages)
    table = variance_table(pages, sizes, series)
    tests, group_sizes = trend_tests(pages, total, sizes)
    figures(pages, sizes, runs, series, top)
    total_by_page = {p['page']: Counter(p['words']) for p in pages if not p['reserved']}
    edges = edge_words(total_by_page)
    significant = sorted([t for t in tests if t['q'] < FDR], key=lambda t: t['p'])
    result = dict(
        settings=dict(window=WINDOW, top=TOP, min_trend_count=MIN_TREND_COUNT,
                      min_group_pages=MIN_GROUP_PAGES, fdr=FDR, permutations=PERMUTATIONS,
                      order='current binding: folio, recto before verso, panel; fRos between f85r2 '
                            'and f86v3; no misbinding correction'),
        page_order=[dict(page=p['page'], section=p['section'], currier=p['currier'],
                         hand=p['hand'], reserved=p['reserved'], tokens=len(p['words']))
                    for p in pages],
        reserved_pages=[p['page'] for p in pages if p['reserved']],
        tokens=int(sizes.sum()), top_words=top, variance=table,
        trend_groups=group_sizes, trend_tests=len(tests), significant_trends=significant,
        edges=edges)
    (OUT / 'results.json').write_text(json.dumps(result, indent=1))
    print(f'{len(pages)} pages, {sum(p["reserved"] for p in pages)} reserved, {sizes.sum()} tokens')
    print('groups', group_sizes)
    print(f'{len(tests)} trend tests, {len(significant)} at q < {FDR}')
    for t in significant:
        print(f"  {t['word']:10s} {t['section']} {t['currier']} h{t['hand']} n={t['pages']} "
              f"rho={t['rho']:+.2f} q={t['q']:.3f} {t['rate_first_third']:.4f}->{t['rate_last_third']:.4f}")
    for t in sorted(tests, key=lambda t: t['p'])[:10]:
        print('  low p', t['word'], t['section'], t['currier'], t['hand'], t['pages'], t['rho'], t['p'], round(t['q'], 3))
    print(f"{'word':10s} count  lang  sec+lang  +hand  +pos  null  p  noise")
    for name, r in table.items():
        print(f"{name:10s} {r['count']:5d}  {r['r2_language']:.2f}  {r['r2_section_language']:.2f}"
              f"      {r['r2_section_language_hand']:.2f}   {r['r2_added_by_position']:+.2f}  "
              f"{r['r2_position_shuffled_mean']:.2f} {r['position_p']:.3f} {r['binomial_noise_share']:.2f}")
    for key in ('first', 'last_paragraph_text', 'f116v'):
        print(key, [(r['locus'], r['word'], r['alternative'], r['elsewhere']) for r in edges[key]])


if __name__ == '__main__':
    main()
