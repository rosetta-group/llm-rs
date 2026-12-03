# Image words: section vocabularies exist, but no word marks pages without images

3 December 2026. Exploratory, not pre-registered. Non-reserved pages only (`split != 'test'`, which
also leaves out the six spent stars B pages). Code: `experiments/image_words.py`; numbers:
[results.json](results.json).

## What was done

- Counted words on 177 non-reserved pages, paragraph text only. The prepared documents keep IVTFF
  paragraph loci; labels, circular and radial text are not in them. This is why zodiac pages are
  absent and astronomical and cosmological pages are short.
- Took the image type from the page's section label. "No image" is the `text` section: 4 Currier B
  pages (930 words) and 1 Currier A page.
- Scored each word by its log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008),
  section against the rest, words with at least 10 tokens.
- Got one-sided p-values by shuffling section labels over page blocks (200,000 shuffles). A block is
  the pages of one folio with one section; they move together because they are not independent.
  Benjamini-Hochberg false discovery rate 5% per comparison.
- Built a false-positive baseline: shuffle section labels within the Currier language (within hand
  for the hand-2 rows), rerun the whole test, count the words found; 50 times.

## Why it was done

Section, Currier language and scribe hand move together. Comparing inside one language, and once
inside one hand, removes the largest confound. The pooled rows are kept to show how much the
confound alone produces.

## Result

| Comparison | Pages (target/rest) | Words found | Found after shuffling (mean, max) |
|---|---|---:|---|
| **Within Currier B** | | | |
| balneological vs rest of B | 16 / 53 | 9 | 0.0, 0 |
| stars vs rest of B | 17 / 52 | 5 | 0.1, 2 |
| herbal vs rest of B | 28 / 41 | 13 | 0.1, 1 |
| cosmological vs rest of B | 4 / 65 | 0 | 0.0, 0 |
| text (no image) vs rest of B | 4 / 65 | 0 | 0.0, 0 |
| illustrated vs text | 65 / 4 | 0 | 1.2, 38 |
| **Within Currier A** | | | |
| pharmaceutical vs rest of A | 16 / 86 | 22 | 0.0, 1 |
| herbal vs rest of A | 85 / 17 | 44 | 0.1, 7 |
| **Within hand 2 (Currier B)** | | | |
| balneological vs rest of hand 2 | 16 / 25 | 10 | 0.0, 2 |
| herbal vs rest of hand 2 | 18 / 23 | 0 | 0.1, 2 |
| **Pooled, confounded with language and hand** | | | |
| herbal vs all others | 114 / 63 | 93 | **29.2, 61** |
| pharmaceutical vs all others | 16 / 161 | 22 | 0.2, 2 |
| balneological vs all others | 16 / 161 | 29 | 0.6, 12 |
| stars vs all others | 17 / 160 | 20 | 0.5, 8 |
| cosmological / astronomical vs all others | 7 / 2 | 0 / 0 | 0.2 / 0.0 |
| text vs all others | 5 / 172 | 1 (`sair`, 6 tokens) | 0.1, 2 |
| illustrated vs text | 172 / 5 | 0 | 0.0, 1 |

Every word found sits on at least 3 page blocks of its section; none is a one-page word.

**Top words in excess, within language** (count in section / rest; pages with the word; log-odds):

- **Balneological (B):** `qol` 87/23, 16 of 16 pages, 1.69; `sol` 31/8, 14 pages, 1.69; `qokal`
  99/47, 16 pages, 1.22; `qokedy` 118/74, 0.99; `shedy` 184/141, 0.83; `qokeedy`, `ol`, `qoky`,
  `lol`. Within hand 2 the list holds: `qol`, `qokal`, `qokeedy`, `shedy`, `sol`, plus `dol` and
  `lshedy`.
- **Stars (B):** `lkeey` 28/3, 16 of 17 pages, 2.01; `l` 84/24, 1.36; `char` 26/8, 1.29; `al`
  100/35, 1.20; `oteedy` 48/22, 0.98.
- **Herbal (B):** `chky` 7/3, 12 of 28 pages, 2.08; `kchdy` 11/6, 1.89; `ykar` 12/10, 1.53; `okam`;
  `chdy` 44/52, 1.24; `s`, `cheky`, `oky`, `kar`, `chckhy`, `dy`, `daiin`.
- **Pharmaceutical (A):** `qokeody` 16/1, 14 of 16 pages, 2.36; `okeol` 31/6, 1.92; `qokey`;
  `qokeol` 25/7, 1.71; `okeey`; `cheody`; `qokeey`; `cheol` 37/26, 1.10; `sheol`, `qokol`, `aiin`,
  `ol`. Many are the `qok-`/`ok-` + `-eol`/`-eey` forms usually called Currier B-like.
- **Herbal (A):** `chaiin` 31/0 and `otchy` 26/0 (absent from pharmaceutical pages); `oty`,
  `qokchy`, `cthor` (1 each elsewhere); `qotchy`, `cthy`, `chy`, `shol`, `sho`, `shor`, `dy`.
- **No image (text section):** none within B. Pooled, only `sair` (6 of 16 tokens), not a usable
  marker.

## Reading

1. **Pages without images have no words of their own.** Four Currier B text pages give 930 words,
   so this test can only find strong effects; it found none.
2. **Each illustrated section in one language has a small excess vocabulary.** Shuffled labels in
   the same language give about 0 words, the real labels 5–44. Balneological B keeps 10 words
   inside hand 2, so its list is not only the scribe's.
3. **The words are mostly common forms used more often.** In Currier B every word found also
   occurs outside its section; the section raises its rate 2–14 times (median 3–5). Herbal A is the
   exception: 21 of its 44 words never occur on the 17 other A pages, which hold only 1,329 words. Balneological B leans on `qo-`/`ol` forms, stars B
   on `al`, `l`, `-eey`, pharmaceutical A on `-eol` endings.
4. **Pooled lists are mostly language.** Shuffling within language alone finds 29 "herbal words"
   on average, a third of the 93 found.

## Limits

- Section still travels with quire and page position: balneological B is all quire M (13), stars B is
  all quire T (20) and mostly hand 3. These words describe sections; they do not show what the images mean.
- Counts near the threshold move with the shuffle number: herbal vs rest of hand 2 finds 0 at
  200,000 shuffles and 5 at 20,000. Treat single borderline words as unstable.
- Exploratory: no protocol was committed before looking, so this needs a fresh test to be a claim.
