# Mechanism tournament, round three: a wider copying family reaches two of three blocks

2 December 2026. Follows [round two](../mechanism-tournament-v2/REPORT.md); [protocol](PROTOCOL.md).
No Voynich text was decoded and the 30 reserved pages were not read.

## What was done

- Replaced the self-citation generator with one wider copying family: words can be copied from
  anywhere earlier in the text (probability up to 0.95), and the first and last word of a line can
  carry a mark.
- Added the two line-position gains to the decision, making twelve features.
- Redrew 12,000 development and 4,800 control simulations, passed the control, and scored the
  same three non-reserved blocks once.

## Why

Round two left two gaps: the manuscript's pages reuse their own words far less than the copying
generator's, and Currier B's line-edge effects fit nothing. This round asks whether a shared word
pool and line-edge marks close both at once.

## Control

| Gate | Result |
|---|---|
| 1. Fresh simulations named, each mechanism and shape, ≥ 90% | passes: 95–99% |
| 2. Left-out `natural` or `copying` called "none", ≥ 80% | passes: 100% |
| 3. Timm control half named `copying`, Naibbe reference named `naibbe` | passes (third scoring) |

Reported, not gated: a left-out `naibbe` text is called "none" 38–55% of the time, a left-out
`grille` text 33–53%. A `copying` call reads "copying or an unmodelled process".

## Manuscript, scored once

| Block | Call | Distance to copying (limit) | Distance to natural / Naibbe / grille | Features outside the copying range |
|---|---|---:|---:|---|
| herbal A | `copying` | 13.9 (38.4) | 498 / 282 / 263 | page vocabulary 0.123, range from 0.146 |
| stars B | **none** | 38.8 (37.2) | 572 / 673 / 741 | length adjacency 0.202, range to 0.195 |
| balneological B | `copying` | 32.9 (40.6) | 702 / 477 / 564 | none |

All three shuffled blocks are called "none", so no call is discounted.

1. **The two gaps mostly close.** Line-first gains of 0.12, 0.54 and 0.39 bits and line-last
   gains of 0.06, 0.27 and 0.30 are inside the family in every block. Page vocabulary is inside
   for both B blocks and just below the range for herbal A.
2. **Stars B misses by 1.6 distance units.** Long words sit next to long words slightly more than
   any simulated copying text allows (0.202 against 0.195), together with the strongest
   line-first effect of the three.
3. **The manuscript sits at one edge of the family, three times.** Page vocabulary is at the
   2nd to 3rd percentile of the simulations in every block (z about −1.1). The texts that match
   copy mostly from the whole earlier text, not from their own page.
4. **The other three mechanisms are further than before.** With line edges in the decision,
   natural language, Naibbe and the grille are 13 to 36 times the copying distance.

## What it does and does not establish

- A copy-and-alter process with a text-wide word pool and line-edge marks can reproduce the
  twelve-feature fingerprint of herbal A and balneological B, and nearly that of stars B.
- **This is a fit made after seeing the data.** The generator's ranges were widened on purpose to
  reach the values round two measured. It shows such a process is sufficient for these features;
  it does not show the manuscript was made that way.
- The family is flexible: it absorbs about half of left-out Naibbe and grille texts. An
  unmodelled process with meaning could produce the same fingerprint.
- Natural language written word for word, the published Naibbe cipher and this table-and-grille
  process remain far from every block.
- One machine, procedural blinding, no significance claims. The reserved pages are the only blind
  text left.

## Next

A blind test is now possible and has one use: freeze this model, predict the twelve features of
the reserved pages' blocks, and score them once. That spends the reserved pages on a mechanism
question, so it is a deliberate decision. The alternative that spends nothing is the label test:
whether label words recur on the pages that draw the same plant, which a pure copying process
does not predict.

## Records and reproduction

[Protocol](PROTOCOL.md), [freeze](freeze.json), [development](development.json),
[control](control.json), [results](results.json). Code: `voynich/mechanisms_v2.py`,
`experiments/mechanism_tournament_v3.py`.

```bash
.venv/bin/python -m experiments.mechanism_tournament_v3 develop   # about 8 minutes on 10 cores
```
