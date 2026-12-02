# Blind test on the reserved pages: stars B is called copying; the two predicted blocks could not be scored

2 December 2026. [Protocol](PROTOCOL.md) and predictions committed before any reserved-page feature
existed (`f51dba8`), frozen at `9c75849`. No Voynich text was decoded.

## What was done

- Took round three's copying family and the other three mechanisms unchanged.
- Redrew all simulations in the page and line layout of three reserved blocks.
- Ran the control per block, then scored the one block that passed, once.

## Why

Round three's copying family was built after seeing the non-reserved pages. The reserved pages
were the only text left that it had not been tuned on.

## Control

| Block | Tokens | Fresh simulations named (≥ 90%) | Left-out natural / copying called "none" (≥ 80%) | Scored |
|---|---:|---|---|---|
| herbal A | 653 | **fails**: Naibbe 85% | 84% / 96% | no |
| stars B | 2,818 | passes: 94–99% | 100% / 99% | yes |
| balneological B | 973 | **fails**: copying 89.5% | 99% / 97% | no |

The published Timm half is named `copying` and the Naibbe reference `naibbe` (a repeat). Reported,
not gated: in the stars B shape a left-out Naibbe text is called "none" 44% of the time and a
left-out grille text 11%.

## Reserved stars B, scored once

| | Call | Distance to copying (limit) | To natural / Naibbe / grille |
|---|---|---:|---:|
| Six reserved pages | `copying` | 16.2 (35.4) | 393 / 255 / 172 |
| Same tokens shuffled | `grille` | 5.2 | 135 / 54 / 17.7 (limit 24.4) |

All twelve features are inside the copying family's simulated range. The furthest is word-length
adjacency, 0.150 against an upper edge of 0.186; it was 0.202 on the non-reserved pages, where it
caused the miss.

## Predictions

| # | Prediction | Outcome |
|---|---|---|
| 1 | Reserved herbal A is called `copying` | **not tested**: block failed its gate |
| 2 | Reserved balneological B is called `copying` | **not tested**: block failed its gate |
| 3 | Nearest is `copying`; the others at least five times further | holds for stars B: 11 to 24 times |
| 4 | Every shuffled block is called "none" | **fails**: shuffled stars B is called `grille` |

## What it does and does not establish

- The copying family fits the one unseen block that could be scored, and that block is the
  section it narrowly missed on the seen pages. The fit did not get worse on unseen text.
- The two predictions that would have tested the round-three fit directly were not tested. The
  reserved herbal A and balneological B blocks are too short for the classifier to pass its own
  control. Their features were never computed; only their line lengths were read.
- Prediction 4 failed. At 2,818 tokens a shuffled text is no longer "none of these": it falls
  inside the grille family. The real pages and their shuffle get different calls, so the call
  still depends on word order, but the "none" answer is weaker at this size than at 7,900 tokens.
- A `copying` call reads "copying or an unmodelled process". The family absorbs 56% of left-out
  Naibbe texts and 89% of left-out grille texts in this shape, so the call rules out natural
  language far more firmly than it rules out other artificial processes.
- Reserved and non-reserved pages are one manuscript. This checks the generator for overfitting,
  not the manuscript against an independent sample. Nothing here bears on meaning.

## State of the reserved pages

| Pages | State |
|---|---|
| stars B: f107r, f107v, f108r, f108v, f114r, f114v | spent |
| herbal A (10 pages), balneological B (3 pages) | line lengths read, text not scored |
| other 11 reserved pages | unread |

## Records and reproduction

[Protocol](PROTOCOL.md), [freeze](freeze.json), [development](development.json),
[control](control.json), [results](results.json). Code: `experiments/mechanism_tournament_v4.py`.
`freeze`, `control` and `target` refuse to overwrite the committed records.
