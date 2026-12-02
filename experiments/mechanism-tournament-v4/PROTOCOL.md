# Mechanism tournament, blind test on the reserved pages: protocol

Declared 2026-12-02, before any reserved-page feature was computed. Binding from the committed
`freeze.json`. The user decided on 2026-12-02 to spend the 30 reserved pages on this test.

## Question

[Round three](../mechanism-tournament-v3/REPORT.md) built a copying family after seeing the
non-reserved pages, and it fitted herbal A and balneological B. Does the same family, unchanged,
fit pages it was not built on?

## What is fixed from round three

The four mechanisms and their parameter ranges (`voynich/mechanisms.py`, `mechanisms_v2.py`, same
file hashes), the twelve features, the decision rule, the simulation counts, the plaintext split,
the gates' thresholds and the reading of a `copying` call as "copying or an unmodelled process".

## What is new

| Item | Round three | Here |
|---|---|---|
| Target pages | non-reserved | reserved only |
| herbal A | 7,178 tokens | 10 pages, 653 tokens |
| stars B | 7,897 tokens | 6 pages, 2,818 tokens |
| balneological B | 5,218 tokens | 3 pages, 973 tokens |
| Simulations | poured into the non-reserved shapes | redrawn in the reserved shapes |
| Control seeds | 30000–30199 | 40000–40199 |
| Gates one and two | all shapes must pass | applied per block; a failing block is not scored |

Eleven reserved pages belong to no block (herbal B, stars A, astronomical, cosmological, text) and
are not read. Only the line lengths of the block pages are read before `target`.

## Predictions, stated before scoring

1. **Reserved herbal A is called `copying`.**
2. **Reserved balneological B is called `copying`.**
3. **In every scored block the nearest mechanism is `copying`,** and natural, Naibbe and grille
   are each at least five times further.
4. **Every shuffled block is called "none".**

Stars B has no predicted call: its non-reserved block missed the limit by 1.6 units (38.8 against
37.2). Its call is reported.

**Reading.** If 1 to 4 hold for the scored blocks, the round-three fit generalises to unseen
pages. If 1 or 2 fails, the fit was tuned to the pages it saw. Either way the result is about a
generator's sufficiency, not about meaning.

## Limits known in advance

- The reserved blocks are 7 to 11 times smaller than the non-reserved ones. Small texts are easier
  to fit. Gate two measures what is left of the power to reject: a left-out `natural` or `copying`
  text must still be called "none" at least 80% of the time in that shape.
- Reserved and non-reserved pages come from the same manuscript. The test checks the generator
  against overfitting, not the manuscript against an independent sample.
- Gate three repeats on the published Timm half and Naibbe reference, both seen in earlier rounds.
- The repository's earlier rule kept these pages closed until a cipher-recovery gate was met. That
  gate is unmet; the pages are spent on this test by decision, and no later test can call them blind.
- One machine, procedural blinding, no significance claims.
