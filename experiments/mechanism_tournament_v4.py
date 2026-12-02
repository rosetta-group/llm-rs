"""Mechanism tournament, blind test: round three's frozen family scored on the reserved pages.

    python -m experiments.mechanism_tournament_v4 develop   # synthetic text and half of the Timm sample only
    python -m experiments.mechanism_tournament_v4 freeze
    python -m experiments.mechanism_tournament_v4 control   # fresh seeds, fresh plaintext, published samples
    python -m experiments.mechanism_tournament_v4 target    # the reserved Voynich pages, once; blocks whose gates passed
See experiments/mechanism-tournament-v4/PROTOCOL.md. Before `target`, only the line lengths of the
reserved pages are read (to fix the shapes). Mechanisms, features and decision rule are round three's.
"""
import json
import multiprocessing
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from voynich import mechanisms_v2 as M
from voynich.data import digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/mechanism-tournament-v4'
STATE = ROOT / 'artifacts/mechanism-tournament-v4'
DATA = ROOT / 'artifacts/data'
SEPARATORS = re.compile(r'[.,\x1c\x1d\s]+')
BLOCKS = dict(herbal_A=('herbal', 'A'), stars_B=('stars', 'B'), balneological_B=('balneological', 'B'))
TRAIN, CALIBRATION, CONTROL = 300, 200, 200          # simulations per mechanism and shape
SHRINK, QUANTILE = .3, .975
MIN_ACCURACY, MIN_NONE = .90, .80                     # gates one and two
STRICT_LEFT_OUT = ('natural', 'copying')        # gate two binds these; the others are reported
CODE = ('voynich/mechanisms.py', 'voynich/mechanisms_v2.py', 'experiments/mechanism_tournament_v4.py')
_worker = {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + '\n')


def lines_of(text):
    lines = [[t for t in SEPARATORS.split(l) if t and '?' not in t] for l in text.split('\n')]
    return [l for l in lines if l]


def manuscript(block):
    section, currier = BLOCKS[block]
    pages = []
    for p in json.loads((DATA / 'zl/documents.json').read_text()):
        if p['split'] == 'test' and p['section'] == section and p['currier'] == currier:
            pages.append(lines_of(p['text']))
    return [p for p in pages if p]


def published(name):
    """Published synthetic samples, whole; their page split has no meaning for a generated text."""
    return [lines_of(p['text']) for p in json.loads((DATA / f'{name}/documents.json').read_text())]


def texts():
    """Every text that is scored, by name. Manuscript text is only loaded on request."""
    timm = published('timm')
    return dict(timm_development=lambda: timm[:len(timm) // 2], timm_control=lambda: timm[len(timm) // 2:],
                naibbe_reference=lambda: published('naibbe'), **{b: (lambda b=b: manuscript(b)) for b in BLOCKS})


def shapes():
    return {name: M.shape_of(load()) for name, load in texts().items()}


SENTENCE_BLOCK = 200


def sentences(role):
    """Alternate blocks of 200 sentences: even blocks for development, odd blocks for the control.
    Round one split each list in half, which put historical and modern Italian on opposite sides."""
    from experiments.language_id import texts as language_texts
    keep = 0 if role == 'development' else 1
    return {language: [s for i, s in enumerate(prior) if (i // SENTENCE_BLOCK) % 2 == keep]
            for language, (prior, _, _) in language_texts().items()}


def job(args):
    name, shape_name, seed, role = args
    if role not in _worker:
        from experiments.joint_development import load_vendor
        _worker.clear(); _worker[role] = (sentences(role), load_vendor(), shapes())
    plain, vendor, all_shapes = _worker[role]
    pages, params = M.simulate(name, all_shapes[shape_name], seed, plain, vendor)
    return dict(mechanism=name, shape=shape_name, seed=seed, params=params, features=M.fingerprint(pages))


def simulate(role, seeds, workers):
    jobs = [(c, s, seed, role) for s in shapes() for c in M.CLASSES for seed in seeds]
    with multiprocessing.Pool(workers) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(job, jobs, chunksize=8)):
            rows.append(row)
            if (i + 1) % 1000 == 0:
                print(f'{i + 1}/{len(jobs)}', flush=True)
    return sorted(rows, key=lambda r: (r['shape'], r['mechanism'], r['seed']))


def vector(features):
    return np.array([features[k] for k in M.FEATURES])


class Model:
    """One Gaussian per mechanism on standardised features, with a 'none of these' rule."""

    def __init__(self, train, calibration, classes=M.CLASSES):
        self.classes = tuple(classes)
        X = {c: np.array([vector(r['features']) for r in train if r['mechanism'] == c]) for c in self.classes}
        pooled = np.vstack(list(X.values()))
        self.mean, self.sd = pooled.mean(0), pooled.std(0) + 1e-9
        self.fit = {}
        for c, x in X.items():
            z = (x - self.mean) / self.sd
            cov = np.cov(z.T)
            cov = (1 - SHRINK) * cov + SHRINK * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(M.FEATURES))
            self.fit[c] = (z.mean(0), np.linalg.inv(cov), np.linalg.slogdet(cov)[1])
        self.limit = {}
        for c in self.classes:
            d = [self.distances(r['features'])[c] for r in calibration if r['mechanism'] == c]
            self.limit[c] = float(np.quantile(d, QUANTILE))

    def distances(self, features):
        z = (vector(features) - self.mean) / self.sd
        return {c: float((z - m) @ inv @ (z - m)) for c, (m, inv, _) in self.fit.items()}

    def call(self, features):
        d = self.distances(features)
        best = min(self.classes, key=lambda c: d[c] + self.fit[c][2])
        return dict(nearest=best, call=best if d[best] <= self.limit[best] else 'none',
                    distance={c: round(v, 2) for c, v in d.items()}, limit=round(self.limit[best], 2))


def split(rows, shape):
    rows = [r for r in rows if r['shape'] == shape]
    return ([r for r in rows if r['seed'] < TRAIN], [r for r in rows if r['seed'] >= TRAIN])


def assess(development, held_out, shape):
    """Accuracy per mechanism on held-out simulations, and how often a mechanism left out of
    training is called 'none of these'."""
    train, calibration = split(development, shape)
    model = Model(train, calibration)
    held = [r for r in held_out if r['shape'] == shape]
    accuracy, left_out = {}, {}
    for c in M.CLASSES:
        mine = [r for r in held if r['mechanism'] == c]
        accuracy[c] = sum(model.call(r['features'])['call'] == c for r in mine) / len(mine)
        others = [k for k in M.CLASSES if k != c]
        without = Model([r for r in train if r['mechanism'] != c], [r for r in calibration if r['mechanism'] != c], others)
        calls = [without.call(r['features'])['call'] for r in mine]
        left_out[c] = dict(none=calls.count('none') / len(calls),
                           mistaken_for={k: calls.count(k) / len(calls) for k in others if calls.count(k)})
    return model, accuracy, left_out


def describe(model, development, shape, pages):
    """Call, distances, and each feature's place in each mechanism's simulations."""
    features = M.fingerprint(pages)
    train, _ = split(development, shape)
    place = {}
    for k in M.FEATURES + M.LINE_FEATURES:
        place[k] = dict(value=round(features[k], 4))
        for c in M.CLASSES:
            sims = np.array([r['features'][k] for r in train if r['mechanism'] == c])
            place[k][c] = dict(z=round(float((features[k] - sims.mean()) / (sims.std() + 1e-9)), 2),
                               low=round(float(np.quantile(sims, .025)), 4), high=round(float(np.quantile(sims, .975)), 4),
                               inside=bool(np.quantile(sims, .025) <= features[k] <= np.quantile(sims, .975)))
    return dict(tokens=sum(len(l) for p in pages for l in p), **model.call(features), features=place)


def develop(workers):
    rows = simulate('development', range(TRAIN + CALIBRATION), workers)
    write(STATE / 'development-simulations.json', rows)
    out = {}
    for shape in shapes():
        _, calibration = split(rows, shape)
        model, accuracy, left_out = assess(rows, calibration, shape)      # optimistic: calibration reused
        out[shape] = dict(accuracy=accuracy, left_out=left_out)
    load = texts()['timm_development']
    model = Model(*split(rows, 'timm_development'))
    out['timm_development']['published_sample'] = describe(model, rows, 'timm_development', load())
    write(OUT / 'development.json', out)
    print(json.dumps({s: dict(accuracy=v['accuracy'], none={c: x['none'] for c, x in v['left_out'].items()}) for s, v in out.items()}, indent=1))
    print('Timm development half:', out['timm_development']['published_sample']['call'])


def committed(path):
    rel = str(path.relative_to(ROOT))
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], cwd=ROOT, capture_output=True).returncode == 0
    clean = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', rel], cwd=ROOT).returncode == 0
    return tracked and clean


def freeze():
    if (OUT / 'freeze.json').exists():
        raise FileExistsError('Already frozen')
    write(OUT / 'freeze.json', dict(
        code_sha256={p: digest(ROOT / p) for p in CODE}, protocol_sha256=digest(OUT / 'PROTOCOL.md'),
        development_simulations_sha256=digest(STATE / 'development-simulations.json'),
        development_sha256=digest(OUT / 'development.json'),
        settings=dict(train=TRAIN, calibration=CALIBRATION, control=CONTROL, shrink=SHRINK, quantile=QUANTILE,
                      min_accuracy=MIN_ACCURACY, min_none=MIN_NONE, strict_left_out=STRICT_LEFT_OUT, features=M.FEATURES, classes=M.CLASSES,
                      blocks=BLOCKS, shapes={k: M.size(v) for k, v in shapes().items()})))


def verify():
    f = json.loads((OUT / 'freeze.json').read_text())
    if not committed(OUT / 'freeze.json'):
        raise RuntimeError('Commit the freeze first')
    for p, h in f['code_sha256'].items():
        if digest(ROOT / p) != h:
            raise RuntimeError(f'{p} changed after the freeze')
    if digest(OUT / 'PROTOCOL.md') != f['protocol_sha256'] or digest(STATE / 'development-simulations.json') != f['development_simulations_sha256']:
        raise RuntimeError('Protocol or development simulations changed after the freeze')
    return json.loads((STATE / 'development-simulations.json').read_text())


def control(workers):
    development = verify()
    if (OUT / 'control.json').exists():
        raise FileExistsError('Control already run')
    fresh = simulate('control', range(40000, 40000 + CONTROL), workers)
    write(STATE / 'control-simulations.json', fresh)
    out, load = dict(shapes={}, published={}), texts()
    for shape in shapes():
        model, accuracy, left_out = assess(development, fresh, shape)
        out['shapes'][shape] = dict(accuracy=accuracy, left_out=left_out)
        if shape in ('timm_control', 'naibbe_reference'):
            out['published'][shape] = describe(model, development, shape, load[shape]())
    blocks = {}
    for b in BLOCKS:
        one = all(a >= MIN_ACCURACY for a in out['shapes'][b]['accuracy'].values())
        two = all(out['shapes'][b]['left_out'][c]['none'] >= MIN_NONE for c in STRICT_LEFT_OUT)
        blocks[b] = dict(held_out_accuracy=one, left_out_mechanism_rejected=two, passed=one and two)
    gate_three = out['published']['timm_control']['call'] == 'copying' and out['published']['naibbe_reference']['call'] == 'naibbe'
    out['gates'] = dict(blocks=blocks, published_samples_named=gate_three,
                        passed=gate_three and any(v['passed'] for v in blocks.values()))
    write(OUT / 'control.json', out)
    print(json.dumps(out['gates']), json.dumps(out['shapes'], indent=1))
    print({k: (v['call'], v['nearest']) for k, v in out['published'].items()})


def target():
    development = verify()
    gates = json.loads((OUT / 'control.json').read_text())['gates']
    if (OUT / 'results.json').exists():
        raise FileExistsError('Target already run')
    if not gates['passed']:
        raise RuntimeError('Control gates failed; the reserved pages are not scored')
    out = dict(gates=gates, reserved_pages_used=True, blocks={})
    for block in BLOCKS:
        if not gates['blocks'][block]['passed']:
            out['blocks'][block] = dict(scored=False, reason='control gates failed for this shape')
            continue
        pages = manuscript(block)
        model = Model(*split(development, block))
        tokens = [w for p in pages for l in p for w in l]
        shuffled = M.pour(random.Random(0).sample(tokens, len(tokens)), M.shape_of(pages))
        out['blocks'][block] = dict(manuscript=describe(model, development, block, pages),
                                    shuffled=describe(model, development, block, shuffled))
    write(OUT / 'results.json', out)
    for block, r in out['blocks'].items():
        print(block, r if 'scored' in r else {k: (v['call'], v['nearest'], v['distance'], v['limit']) for k, v in r.items()})


if __name__ == '__main__':
    command = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    dict(develop=lambda: develop(workers), freeze=freeze, control=lambda: control(workers), target=target)[command]()
