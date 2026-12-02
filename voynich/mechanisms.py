"""Text-generating mechanisms and the fingerprint statistics used to tell them apart.

A text is a list of pages, a page a list of lines, a line a list of tokens. A shape is the same
nesting with line lengths only. Every generator fills a given shape, so every comparison is made
at the size and layout of the text it is compared with.

Mechanisms:
    natural        running words of a known language, in order
    naibbe         the published Naibbe cipher of a known language (vendor encoder)
    self_citation  copy an earlier word, usually from the line above, and alter it
                   (after Timm and Schinner 2019; this implementation is ours)
    grille         three syllable tables read through a moving card with three holes
                   (after Rugg 2004; this implementation is ours)
"""
import math
import random
from collections import Counter, defaultdict

CLASSES = ('natural', 'naibbe', 'self_citation', 'grille')
# Used by the classifier. Line-position gains are reported separately: any mechanism could be
# decorated at line edges, so they describe a text without deciding its mechanism.
FEATURES = ('order', 'copy_adjacent', 'copy_page', 'copy_other', 'page_vocabulary', 'near_hapax',
            'hapax_types', 'length_adjacency', 'type_token', 'repeat')
LINE_FEATURES = ('line_first', 'line_last')
DISCOUNT, UNSEEN = .75, 1 / 50000


# ---------------------------------------------------------------- shapes
def shape_of(pages):
    return [[len(line) for line in page] for page in pages]


def size(shape):
    return sum(sum(page) for page in shape)


def pour(tokens, shape):
    """Fill a shape with a token stream, in order."""
    if len(tokens) < size(shape):
        raise ValueError(f'{len(tokens)} tokens cannot fill a shape of {size(shape)}')
    out, i = [], 0
    for page in shape:
        lines = []
        for n in page:
            lines.append(list(tokens[i:i + n])); i += n
        out.append(lines)
    return out


# ---------------------------------------------------------------- fingerprint
def _unigram(train):
    counts = Counter(w for line in train for w in line)
    total, types = sum(counts.values()), len(counts)
    return lambda w: max(counts[w] - DISCOUNT, 0) / total + DISCOUNT * types / total * UNSEEN


def _conditional(counter, w, backoff):
    total = sum(counter.values())
    return max(counter[w] - DISCOUNT, 0) / total + DISCOUNT * len(counter) / total * backoff


def bigram_gain(lines, folds=5):
    """Held-out bits per token saved by knowing the previous token of the same line."""
    saved = n = 0
    for fold in range(folds):
        train = [l for i, l in enumerate(lines) if i % folds != fold]
        unigram = _unigram(train)
        following = defaultdict(Counter)
        for line in train:
            for a, b in zip(line, line[1:]):
                following[a][b] += 1
        for line in (l for i, l in enumerate(lines) if i % folds == fold):
            for a, b in zip(line, line[1:]):
                u = unigram(b)
                p = _conditional(following[a], b, u) if a in following else u
                saved += math.log2(p / u); n += 1
    return saved / max(n, 1)


def order_information(pages, shuffles=2):
    """Bigram gain of the text minus that of the same lines with their tokens shuffled."""
    lines = [l for p in pages for l in p]
    null = []
    for seed in range(shuffles):
        rng = random.Random(seed)
        null.append(bigram_gain([rng.sample(l, len(l)) for l in lines]))
    return bigram_gain(lines) - sum(null) / len(null)


def line_position_gain(pages, folds=5):
    """Held-out bits saved on the first and last token of a line by knowing its position,
    each minus the same saving on interior tokens (which removes the smoothing cost)."""
    lines = [l for p in pages for l in p if len(l) >= 3]
    saved = dict(first=[0, 0], last=[0, 0], interior=[0, 0])
    for fold in range(folds):
        train = [l for i, l in enumerate(lines) if i % folds != fold]
        unigram = _unigram(train)
        by = dict(first=Counter(l[0] for l in train), last=Counter(l[-1] for l in train),
                  interior=Counter(w for l in train for w in l[1:-1]))
        for line in (l for i, l in enumerate(lines) if i % folds == fold):
            for i, w in enumerate(line):
                k = 'first' if i == 0 else 'last' if i == len(line) - 1 else 'interior'
                u = unigram(w)
                saved[k][0] += math.log2(_conditional(by[k], w, u) / u); saved[k][1] += 1
    mean = {k: v[0] / max(v[1], 1) for k, v in saved.items()}
    return mean['first'] - mean['interior'], mean['last'] - mean['interior']


def page_cache_gain(pages, weight=.2):
    """Leave-one-out bits saved by mixing the rest of the page into the rest of the text."""
    flat = [[w for l in p for w in l] for p in pages]
    everything = Counter(w for p in flat for w in p)
    total, types = sum(everything.values()), len(everything)
    saved = n = 0
    for page in flat:
        if len(page) < 20 or len(page) == total:
            continue
        here = Counter(page); rest = total - len(page)
        for w in page:
            g = max(everything[w] - here[w] - DISCOUNT, 0) / rest + DISCOUNT * types / rest * UNSEEN
            saved += math.log2((weight * (here[w] - 1) / (len(page) - 1) + (1 - weight) * g) / g); n += 1
    return saved / max(n, 1)


def page_vocabulary(pages, shuffles=2):
    """Page cache gain minus that of the same shape with all tokens shuffled across pages."""
    flat = [w for p in pages for l in p for w in l]
    null = []
    for seed in range(shuffles):
        null.append(page_cache_gain(pour(random.Random(seed).sample(flat, len(flat)), shape_of(pages))))
    return page_cache_gain(pages) - sum(null) / len(null)


def near(a, b):
    """True if the two forms are equal or one substitution, insertion or deletion apart."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def copy_locality(pages, seed=0):
    """Share of tokens (3+ glyphs) with a near form in the line above, in a non-adjacent line of
    the same page, and in a random line of another page."""
    rng = random.Random(seed)
    every = [(i, line) for i, page in enumerate(pages) for line in page]
    hits, n = [0, 0, 0], 0
    for pi, page in enumerate(pages):
        if len(page) < 4 or len(pages) < 2:
            continue
        for li in range(1, len(page)):
            far = [j for j in range(len(page)) if abs(j - li) > 1]
            if not far:
                continue
            same = page[rng.choice(far)]
            while True:
                qi, other = rng.choice(every)
                if qi != pi:
                    break
            for w in page[li]:
                if len(w) < 3:
                    continue
                n += 1
                for k, line in enumerate((page[li - 1], same, other)):
                    hits[k] += any(near(w, v) for v in line)
    return [h / max(n, 1) for h in hits]


def near_hapax(tokens, frequent=5):
    """Share of tokens that occur once and sit one edit from a form seen `frequent`+ times, and
    the share of distinct forms that occur once."""
    counts = Counter(tokens)
    common = defaultdict(list)
    for w, c in counts.items():
        if c >= frequent:
            common[len(w)].append(w)
    once = [w for w, c in counts.items() if c == 1]
    hit = sum(1 for w in once if any(near(w, v) for d in (-1, 0, 1) for v in common[len(w) + d]))
    return hit / max(len(tokens), 1), len(once) / max(len(counts), 1)


def length_adjacency(pages):
    xs, ys = [], []
    for page in pages:
        for line in page:
            for a, b in zip(line, line[1:]):
                xs.append(len(a)); ys.append(len(b))
    n = len(xs)
    if n < 2:
        return 0.
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx, vy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx and vy else 0.


def fingerprint(pages):
    tokens = [w for p in pages for l in p for w in l]
    pairs = [(a, b) for p in pages for l in p for a, b in zip(l, l[1:])]
    adjacent, same, other = copy_locality(pages)
    hapax, hapax_types = near_hapax(tokens)
    first, last = line_position_gain(pages)
    return dict(order=order_information(pages), copy_adjacent=adjacent, copy_page=same, copy_other=other,
                page_vocabulary=page_vocabulary(pages), near_hapax=hapax, hapax_types=hapax_types,
                length_adjacency=length_adjacency(pages), type_token=len(set(tokens)) / len(tokens),
                repeat=sum(a == b for a, b in pairs) / max(len(pairs), 1), line_first=first, line_last=last)


# ---------------------------------------------------------------- generators
PREFIXES = ('o', 'qo', 'y', 'd', 's', 'ch', 'sh', 'l', 'ol', 'da', 'sa', 'ot', 'ok', 'qok', 'qot', 'yk',
            'yt', 'cth', 'ckh', 'p', 't', 'k', 'f', 'cph', 'lk', 'or', 'ar', 'al', 'che', 'she')
MIDDLES = ('e', 'ee', 'eee', 'o', 'a', 'k', 't', 'ke', 'te', 'ko', 'to', 'ch', 'che', 'cho', 'chee', 'sh',
           'she', 'sho', 'd', 'l', 'r', 'od', 'ol', 'or', 'ed', 'eed', 'eo', 'kch', 'tch', 'ckh', 'cth',
           'al', 'ar', 'ai')
SUFFIXES = ('y', 'dy', 'edy', 'eedy', 'ey', 'eey', 'in', 'iin', 'aiin', 'ain', 'ar', 'or', 'al', 'ol',
            'am', 'om', 'an', 's', 'os', 'r', 'l', 'm', 'ody', 'hy', 'chy', 'shy', 'iir', 'air')
SIMILAR = ('ao', 'kt', 'pf', 'rs', 'ld', 'ey', 'nm', 'dr', 'sl')
ADDABLE = ('q', 'o', 'y', 'd', 'l', 's', 'ch', 'sh', 'ol', 'qo')
ENDINGS = ('y', 'dy', 'in', 'iin', 'ar', 'al', 'ol', 'or', 'am', 's', 'edy', 'ey', 'aiin', 'ain')


class Grammar:
    """A random three-slot word grammar: a subset of each table with Zipf-like weights."""

    def __init__(self, rng):
        self.slots = []
        for table, empty in ((PREFIXES, rng.uniform(.15, .5)), (MIDDLES, rng.uniform(.05, .35)),
                             (SUFFIXES, rng.uniform(.05, .3))):
            items = rng.sample(table, rng.randint(len(table) // 2, len(table)))
            exponent = rng.uniform(.7, 1.5)
            weights = [(i + 1) ** -exponent for i in range(len(items))]
            scale = (1 - empty) / sum(weights)
            self.slots.append(([''] + items, [empty] + [w * scale for w in weights]))

    def part(self, slot, rng):
        items, weights = self.slots[slot]
        return rng.choices(items, weights)[0]

    def word(self, rng):
        while True:
            w = ''.join(self.part(s, rng) for s in range(3))
            if w:
                return w


def alter(word, rng, grammar):
    """One small change, of the kinds described for the self-citation hypothesis."""
    for _ in range(8):
        kind = rng.random()
        if kind < .40:      # swap a glyph for a similar one
            spots = [(i, g) for i, c in enumerate(word) for g in SIMILAR if c in g]
            if spots:
                i, g = rng.choice(spots)
                new = word[:i] + (g[1] if word[i] == g[0] else g[0]) + word[i + 1:]
            else:
                continue
        elif kind < .55:    # add a prefix
            new = rng.choice(ADDABLE) + word
        elif kind < .68:    # drop the first glyph
            new = word[1:]
        elif kind < .86:    # replace the ending
            cut = rng.randint(1, min(3, len(word)))
            new = word[:-cut] + rng.choice(ENDINGS)
        elif kind < .93:    # double or undouble e / i
            spots = [i for i, c in enumerate(word) if c in 'ei']
            if not spots:
                continue
            i = rng.choice(spots)
            new = word[:i] + word[i] + word[i:] if rng.random() < .5 else word[:i] + word[i + 1:]
        else:               # delete one glyph
            i = rng.randrange(len(word))
            new = word[:i] + word[i + 1:]
        if new and new != word and len(new) <= 10:
            return new
    return grammar.word(rng)


def self_citation(shape, rng):
    grammar = Grammar(rng)
    p_new, p_alter = rng.uniform(.005, .3), rng.uniform(.05, .9)
    p_above, p_far = rng.uniform(.05, .8), rng.uniform(0., .6)
    window, carry = rng.randint(10, 200), rng.uniform(.3, 1.)
    edge = rng.uniform(.1, .5) if rng.random() < .5 else 0.
    params = dict(p_new=p_new, p_alter=p_alter, p_above=p_above, p_far=p_far, window=window, carry=carry, edge=edge)
    pages, previous_page, everything = [], [], []
    for page_shape in shape:
        lines, recent = [], (previous_page[-window:] if rng.random() < carry else [])
        for n in page_shape:
            line = []
            for j in range(n):
                above = lines[-1] if lines else []
                if rng.random() < p_new or not (above or recent):
                    w = grammar.word(rng)
                else:
                    if everything and rng.random() < p_far:       # anywhere earlier in the text
                        w = rng.choice(everything)
                    elif above and rng.random() < p_above:        # the line above, near the same position
                        w = above[min(max(j + rng.randint(-2, 2), 0), len(above) - 1)]
                    else:                                         # the last `window` tokens
                        w = rng.choice(recent[-window:]) if recent else rng.choice(above)
                    if rng.random() < p_alter:
                        w = alter(w, rng, grammar)
                if edge and j == 0 and rng.random() < edge:
                    w = rng.choice('ptsdy') + w
                if edge and j == n - 1 and n > 1 and len(w) > 2 and rng.random() < edge:
                    w = w.rstrip('nlrsy') + rng.choice(('m', 'am', 'g'))
                line.append(w); recent.append(w); everything.append(w)
            lines.append(line)
        pages.append(lines); previous_page = [w for l in lines for w in l]
    return pages, params


def grille(shape, rng):
    grammar = Grammar(rng)
    cells, restart_per_page = rng.randint(400, 2000), rng.random() < .5
    table = [[grammar.part(slot, rng) for _ in range(cells)] for slot in range(3)]
    card = lambda: [rng.randrange(cells) for _ in range(3)]      # where the three holes sit on the tables
    params = dict(cells=cells, restart_per_page=restart_per_page)
    offsets, at, tokens = card(), 0, []
    for page in shape:
        if restart_per_page:
            offsets, at = card(), 0
        for _ in range(sum(page)):
            while True:
                if at == cells:                                    # table exhausted: cut a new card
                    offsets, at = card(), 0
                w = ''.join(table[s][(at + offsets[s]) % cells] for s in range(3))
                at += 1
                if w:
                    break
            tokens.append(w)
    return pour(tokens, shape), params


def natural(shape, rng, sentences):
    """`sentences`: language -> list of normalised sentences (words separated by spaces)."""
    language = rng.choice(sorted(sentences))
    pool, need = sentences[language], size(shape)
    start = rng.randrange(len(pool))
    tokens, i = [], start
    while len(tokens) < need:
        tokens.extend(pool[i % len(pool)].split()); i += 1
        if i - start > 2 * len(pool) + need:
            raise ValueError('Not enough text')
    return pour(tokens, shape), dict(language=language, start=start)


RESPACINGS = (9, 13, 17, 21, 27)


def naibbe(shape, rng, sentences, vendor):
    language = rng.choice(sorted(sentences))
    respacing, use_78, removal = rng.choice(RESPACINGS), rng.random() < .5, rng.uniform(0., .1)
    pool, need = sentences[language], size(shape)
    start = rng.randrange(len(pool))
    letters, i = [], start
    while sum(map(len, letters)) < 3 * need + 2000:      # at least 0.5 tokens per letter at every setting
        letters.append(pool[i % len(pool)].replace(' ', '')); i += 1
    vendor.RESPACING = respacing; vendor.UNAMBIGUOUS = True
    random.seed(rng.getrandbits(32))                      # the vendor encoder draws from the global generator
    cipher = vendor.encrypt_naibbe(''.join(letters), vendor.naibbe_tables, vendor.placeholder_to_glyph, use_78=use_78)
    tokens = vendor.respace_line(' '.join(cipher), removal).split()
    return pour(tokens, shape), dict(language=language, start=start, respacing=respacing, deck=78 if use_78 else 56,
                                     space_removal=removal)


def simulate(name, shape, seed, sentences=None, vendor=None):
    rng = random.Random(f'{name}|{seed}')
    if name == 'natural':
        return natural(shape, rng, sentences)
    if name == 'naibbe':
        return naibbe(shape, rng, sentences, vendor)
    if name == 'self_citation':
        return self_citation(shape, rng)
    if name == 'grille':
        return grille(shape, rng)
    raise ValueError(name)
