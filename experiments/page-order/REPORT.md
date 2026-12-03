# Word frequency along the pages, and the first and last words

3 December 2026. Exploratory, not pre-registered. Non-reserved pages only: the 30 reserved pages
are kept as gaps and never read. Code: `experiments/page_order.py`; numbers:
[results.json](results.json).

**Answer.** Word rates change in steps at section and language boundaries, not by drift. Section,
language and hand explain 12–80% of a word's page-to-page variation; a steady trend inside a
section adds no more than shuffled page order does for 27 of the 34 words checked. No word trends
inside a section after correction (0 of 291 tests). The text opens with `fachys ykal ar ataiin`
(f1r.1) and its paragraph text ends with `qol ain ary` (f116r.50); four of the first ten words
occur nowhere else.

## Page order

Current binding: folio number, recto before verso, then foldout panel (f89r1, f89r2, …). The
Rosettes foldout sits as f85r1, f85r2, fRos, then f86v3–f86v6. No correction for suspected
misbinding (for example the interleaving of herbal A and B bifolios); the transcription notes
none. The 20 pages with only labels or circle text (most of the zodiac, f57v, f65r, f116v) have
no paragraph text in the dataset, so they are not on the curves. 207 pages, 177 read, 28,006
words.

## Figures

![Top 30 words along the manuscript](top-words-heatmap.png)

![Word families along the manuscript](families-lines.png)

Rates are smoothed over 7 pages inside each run of one section and one Currier language, so a
section change shows as a step, not a slope. Dark blue means the word is absent there.

## What explains a word's rate

Share of the token-weighted page-to-page variance in each word's rate. "Position" is one straight
line per section-language-hand group; "shuffled" is the same fit with page order shuffled inside
each group (1,000 times). "Noise" is the share expected from counting alone.

| Word | Count | Language | + section | + hand | + position (shuffled) | p | Noise |
|---|---|---|---|---|---|---|---|
| daiin | 700 | 0.35 | 0.38 | 0.38 | +0.02 (0.02) | 0.30 | 0.30 |
| ol | 439 | 0.07 | 0.38 | 0.39 | +0.04 (0.08) | 0.68 | 0.28 |
| chedy | 375 | 0.56 | 0.67 | 0.68 | +0.02 (0.03) | 0.73 | 0.28 |
| aiin | 361 | 0.12 | 0.42 | 0.51 | +0.04 (0.06) | 0.79 | 0.38 |
| shedy | 327 | 0.32 | 0.65 | 0.68 | +0.06 (0.03) | 0.04 | 0.17 |
| qokeedy | 225 | 0.24 | 0.50 | 0.50 | +0.02 (0.04) | 0.53 | 0.16 |
| chor | 181 | 0.37 | 0.41 | 0.41 | +0.11 (0.01) | 0.001 | 0.46 |
| dal | 173 | 0.01 | 0.15 | 0.19 | +0.18 (0.09) | 0.005 | 0.54 |
| qok- words | 2,412 | 0.33 | 0.68 | 0.69 | +0.03 (0.02) | 0.37 | 0.12 |
| -edy words | 3,002 | 0.61 | 0.79 | 0.80 | +0.04 (0.02) | 0.15 | 0.03 |
| -aiin words | 2,924 | 0.03 | 0.23 | 0.28 | +0.02 (0.04) | 0.90 | 0.24 |
| ch- words | 4,487 | 0.12 | 0.21 | 0.25 | +0.03 (0.03) | 0.47 | 0.19 |

All 34 rows (top 30 words and four families) are in `results.json`.

1. **Language and section carry the signal.** `-edy` words: language alone explains 61%, section
   and language 79%, and counting noise only 3%. `chedy`, `shedy` and `qokeedy` are near zero in
   herbal A and peak in balneological B.
2. **Steady drift inside a section is not found.** For 27 of 34 words the position line adds what
   shuffled order adds. Seven have p < 0.05 before correction (`chor`, `dal`, `s`, `shedy`, `al`,
   `qokain`, `dy`);
   only `chor` (p = 0.001) survives correction across the 34.
3. **No single within-section trend survives.** Spearman correlation of page rate with page order
   inside each group of at least 8 pages (herbal A hand 1, herbal B hand 2, balneological B,
   pharmaceutical A, stars B hand 3), for words seen at least 40 times, 291 tests: 0 at FDR 5%.
   The closest is `chor` falling along herbal A (ρ = −0.40, q = 0.058).
4. **Much variation is left over.** For `daiin`, section, language and hand explain 38%, counting
   noise 30%, and about 30% is page-level change that is not a straight trend.

## First and last words

f1r and f116r are not reserved. "Elsewhere" counts the word on all other non-reserved pages
(paragraph text only).

| Locus | Word | Elsewhere | | Locus | Word | Elsewhere |
|---|---|---|---|---|---|---|
| f1r.1 | fachys | 0 | | f116r.49 | qor | 14 |
| f1r.1 | ykal | 4 | | f116r.49 | arom | 0 |
| f1r.1 | ar | 257 | | f116r.49 | ol | 431 |
| f1r.1 | ataiin | 0 | | f116r.49 | lkan | 0 |
| f1r.1 | shol | 147 | | f116r.50 | sodal | 1 |
| f1r.1 | shory | 4 | | f116r.50 | ch | 5 |
| f1r.1 | cthres (or otores) | 0 (0) | | f116r.50 | al | 150 |
| f1r.1 | y | 196 | | f116r.50 | chcthy | 64 |
| f1r.1 | kor | 20 | | f116r.50 | chckhy | 107 |
| f1r.1 | sholdy | 7 | | f116r.50 | qol | 108 |
| f1r.2 | sory | 0 | | f116r.50 | ain | 67 |
| f1r.2 | ckhar | 1 | | f116r.50 | ary | 12 |

- **Rare words open the text.** Four of the first ten words (`fachys`, `ataiin`, `cthres`, and
  `sory` in line 2) occur nowhere else. The seventh word is read `cthres` or `otores`.
- **f1r notes.** A key-like sequence in the right margin, added after the text, looks like the
  Roman alphabet (a to r, j missing, l–n unreadable). The page carries the signature of Jacobus de
  Tepenecz at the bottom. A thick non-Voynich symbol like an underlined 29 sits after line 1;
  paragraphs 2 and 3 open with similar symbols. Each paragraph ends with right-justified words
  (`ydaraishy`, `dain os teody`, `otol daiiin`, `dchaiin`).
- **The end is ordinary.** The last paragraph words of f116r are common stars-B words, except
  `arom` and `lkan`. In `ch,al` and `qol,ain,ary` the comma marks an uncertain space.
- **f116v is marginalia.** Its only Voynich-script locus is `oror sheey` (f116v.1; `oror` 5
  elsewhere, `sheey` 109). The transcription says the page also has a key-like sequence and
  non-Voynich writing mixed with Voynich script, transcribed in comments as lines like
  `+ nuchicon oladab… + multo… + … + maria +` and a German-like line ending "so nim gaf mich o".

## Limits

- Section, language, hand and quire move together, so "position inside a group" is the only drift
  measure that holds them fixed. Herbal A is spread over f1–f96 with herbal B pages between.
- Groups other than herbal A have 16–18 pages, so only strong trends (|ρ| above about 0.7) would
  pass correction there.
- Binding order is not writing order. A trend in folio order would not prove a trend in time.
