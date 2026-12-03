"""Words in excess on pages with each type of image, within and across Currier languages.

    poetry run python -m experiments.image_words

Exploratory: no protocol was committed before looking. Paragraph text only (the prepared
documents keep IVTFF paragraph loci; labels and circular text are not in them). Reserved
(`split == 'test'`) pages are never read. "No image" is the `text` section; image type is the
section label.

Per word: log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008), z-scored.
One-sided p from a permutation of section labels over page blocks (pages of one folio with one
section move together, because they are not independent). Benjamini-Hochberg FDR per comparison.
False-positive baseline: the same test after shuffling section labels within the stratum
(Currier language, or hand for the within-hand rows), repeated SHUFFLES times.
"""
import json
from collections import Counter, defaultdict

import numpy as np

from experiments.label_cribs import ROOT, tokens

OUT = ROOT / 'experiments/image-words'
MIN_TOKENS, ALPHA0, FDR = 10, 1000.0, 0.05
PERMS, SHUFFLES, SHUFFLE_PERMS, SEED = 200000, 50, 20000, 42
FEW_BLOCKS = 3  # a word on fewer target blocks than this is flagged, not a section word


def load():
    pages = [p for p in json.loads((ROOT / 'artifacts/data/zl/documents.json').read_text())
             if p['split'] != 'test']
    blocks = defaultdict(lambda: {'pages': [], 'words': Counter()})
    for p in pages:
        b = blocks[(p['folio'], p['section'], p['currier'], p['hand'])]
        b['pages'].append(p['page'])
        b['words'].update(tokens(p['text']))
    keys = sorted(blocks)
    vocab = sorted({w for k in keys for w in blocks[k]['words']})
    index = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(keys), len(vocab)))
    for r, k in enumerate(keys):
        for w, c in blocks[k]['words'].items():
            X[r, index[w]] = c
    meta = [dict(folio=k[0], section=k[1], currier=k[2], hand=k[3], pages=blocks[k]['pages']) for k in keys]
    return meta, np.array(vocab), X


def zscores(masks, X, prior):
    """Monroe z for target (mask) vs the rest; masks is (perms, units) of 0/1."""
    yi = masks @ X
    yj = X.sum(0) - yi
    ni, nj, a0 = yi.sum(1, keepdims=True), yj.sum(1, keepdims=True), prior.sum()
    d = np.log((yi + prior) / (ni + a0 - yi - prior)) - np.log((yj + prior) / (nj + a0 - yj - prior))
    return d / np.sqrt(1 / (yi + prior) + 1 / (yj + prior)), d


def bh(p):
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def permuted(target, strata, n, rng):
    """n label vectors: target labels shuffled within each stratum."""
    out = np.repeat(target[None, :], n, 0).astype(float)
    for st in np.unique(strata):
        idx = np.where(strata == st)[0]
        order = rng.random((n, len(idx))).argsort(1)
        out[:, idx] = target[idx][order]
    return out


def test(target, strata, X, rng, perms, chunk=10000):
    keep = X.sum(0) >= MIN_TOKENS
    Xk = X[:, keep]
    prior = ALPHA0 * Xk.sum(0) / Xk.sum()
    z, d = zscores(target[None, :].astype(float), Xk, prior)
    exceed = np.zeros(keep.sum())
    for start in range(0, perms, chunk):
        zp, _ = zscores(permuted(target, strata, min(chunk, perms - start), rng), Xk, prior)
        exceed += (zp >= z).sum(0)
    p = (1 + exceed) / (1 + perms)
    return keep, z[0], d[0], p, bh(p)


def comparison(name, kind, units, target, strata, meta, vocab, X, rng, null_strata=None):
    """strata: where the permutation test shuffles; null_strata: where the baseline shuffles labels."""
    units = np.asarray(units)
    Xu, t, s = X[units], target[units].astype(int), strata[units]
    ns = s if null_strata is None else null_strata[units]
    keep, z, d, p, q = test(t, s, Xu, rng, PERMS)
    words = vocab[keep]
    Xk = Xu[:, keep]
    nt, nr = Xk[t == 1].sum(), Xk[t == 0].sum()
    hits = []
    for i in np.argsort(-z):
        if q[i] >= FDR:
            continue
        on = Xk[t == 1, i] > 0
        hits.append(dict(word=str(words[i]), target=int(Xk[t == 1, i].sum()), rest=int(Xk[t == 0, i].sum()),
                         target_blocks=int(on.sum()),
                         target_pages=int(sum(len(meta[u]['pages']) for u, o in zip(units[t == 1], on) if o)),
                         per_1000_target=round(1000 * Xk[t == 1, i].sum() / nt, 2),
                         per_1000_rest=round(1000 * Xk[t == 0, i].sum() / nr, 2),
                         log_odds=round(float(d[i]), 3), z=round(float(z[i]), 2),
                         p=round(float(p[i]), 5), q=round(float(q[i]), 4),
                         few_pages=bool(on.sum() < FEW_BLOCKS)))
    null = []
    for _ in range(SHUFFLES):
        shuffled = permuted(t, ns, 1, rng)[0].astype(int)
        null.append(int((test(shuffled, s, Xu, rng, SHUFFLE_PERMS)[4] < FDR).sum()))
    # observed count with the baseline's permutation number, so the two are comparable
    observed_small = int((test(t, s, Xu, rng, SHUFFLE_PERMS)[4] < FDR).sum())
    return dict(name=name, kind=kind,
                target_blocks=int(t.sum()), rest_blocks=int((1 - t).sum()),
                target_pages=int(sum(len(meta[u]['pages']) for u in units[t == 1])),
                rest_pages=int(sum(len(meta[u]['pages']) for u in units[t == 0])),
                target_tokens=int(nt), rest_tokens=int(nr), words_tested=int(keep.sum()),
                found=len(hits), found_section_words=sum(not h['few_pages'] for h in hits),
                found_at_baseline_perms=observed_small,
                shuffled_found_mean=round(float(np.mean(null)), 2),
                shuffled_found_median=float(np.median(null)), shuffled_found_max=int(max(null)),
                shuffled_found=null, words=hits)


def main():
    rng = np.random.default_rng(SEED)
    meta, vocab, X = load()
    sec = np.array([m['section'] for m in meta])
    cur = np.array([m['currier'] for m in meta])
    hand = np.array([m['hand'] for m in meta])
    image = sec != 'text'
    runs = []

    def run(name, kind, units, target, strata, null_strata=None):
        runs.append(comparison(name, kind, np.where(units)[0], target, strata, meta, vocab, X, rng, null_strata))
        r = runs[-1]
        print(f"{name:45s} {r['target_pages']:3d}/{r['rest_pages']:3d} pages  found {r['found']:3d} "
              f"(section words {r['found_section_words']:3d})  shuffled mean {r['shuffled_found_mean']}")

    # within Currier B: each section vs the rest of B
    B = cur == 'B'
    for s in ['balneological', 'stars', 'herbal', 'cosmological', 'text']:
        run(f'B: {s} vs rest of B', 'within-language', B, sec == s, cur)
    run('B: illustrated vs text', 'within-language', B, image, cur)
    # within Currier A
    A = cur == 'A'
    for s in ['pharmaceutical', 'herbal']:
        run(f'A: {s} vs rest of A', 'within-language', A, sec == s, cur)
    # within hand 2 (Currier B): balneological, herbal, cosmological, text share one scribe
    H2 = B & (hand == '2')
    for s in ['balneological', 'herbal']:
        run(f'B hand 2: {s} vs rest of hand 2', 'within-hand', H2, sec == s, hand)
    # pooled, confounded with language and hand: free permutation; baseline shuffles within language
    allp = np.ones(len(meta), bool)
    one = np.zeros(len(meta), int)
    for s in ['herbal', 'pharmaceutical', 'balneological', 'stars', 'cosmological', 'astronomical', 'text']:
        run(f'pooled: {s} vs all others', 'pooled-confounded', allp, sec == s, one, cur)
    run('pooled: illustrated vs text', 'pooled-confounded', allp, image, one, cur)

    cross = Counter((m['currier'], m['section'], m['hand']) for m in meta for _ in m['pages'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(dict(
        status='exploratory', text='paragraph loci only (labels, circular and radial text excluded)',
        pages=int(sum(len(m['pages']) for m in meta)), blocks=len(meta),
        settings=dict(min_tokens=MIN_TOKENS, alpha0=ALPHA0, fdr=FDR, perms=PERMS, shuffles=SHUFFLES,
                      shuffle_perms=SHUFFLE_PERMS, seed=SEED, few_blocks=FEW_BLOCKS),
        pages_by_currier_section_hand=[dict(currier=c, section=s, hand=h, pages=n)
                                       for (c, s, h), n in sorted(cross.items())],
        comparisons=runs), indent=1))


if __name__ == '__main__':
    main()
