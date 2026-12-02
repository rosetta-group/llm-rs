# Mechanism tournament: no tested process fits the Currier B pages; herbal A sits at the edge of the copying family

2 December 2026. Covers [round one](../mechanism-tournament/PROTOCOL.md) and
[round two](PROTOCOL.md). No Voynich text was decoded and the 30 reserved pages were not read.

## What was done

- Built four text generators: natural language, the Naibbe cipher, self-citation (copy an earlier
  word and alter it) and a table-and-grille process.
- Measured ten key-free statistics on 12,000 simulated texts per round, each poured into the exact
  page and line layout of the text it is compared with.
- Fitted a classifier that can answer "none of these", tested it on fresh simulations and on
  published Timm and Naibbe samples, then scored three blocks of non-reserved manuscript pages once.

## Why

The language screen of 30 September assumed Naibbe and could not conclude. This test asks the
earlier question: which kind of process produces text like this at all?

## Control

| Gate | Round one | Round two |
|---|---|---|
| 1. Fresh simulations named, each mechanism and shape, ≥ 90% | **fails**: natural 83.5–90% | passes: 92–100% |
| 2. Left-out `natural` or `self_citation` called "none", ≥ 80% | passes: 100% | passes: 100% |
| 3. Published Timm half named `self_citation`, Naibbe reference named `naibbe` | passes | passes (repeat) |

Round one's misses were all "none" calls on Italian and Old French: its plaintext halves held
different genres. Round two split plaintext by alternating 200-sentence blocks and redrew every
simulation. Round one did not score the manuscript.

Reported, not gated: a left-out `naibbe` text is called "none" 47–61% of the time and a left-out
`grille` text 35–55%; most of the rest is called `self_citation`. A `self_citation` call therefore
reads as "self-citation or an unmodelled process", as declared before the control.

## Manuscript, scored once

| Block | Tokens | Call | Nearest | Distance to nearest (limit) | Distance to natural / Naibbe / grille |
|---|---:|---|---|---:|---:|
| herbal A | 7,178 | `self_citation` | self-citation | 24.7 (25.9) | 461 / 251 / 217 |
| stars B | 7,897 | **none** | self-citation | 32.5 (18.8) | 279 / 319 / 328 |
| balneological B | 5,218 | **none** | self-citation | 32.6 (21.5) | 556 / 237 / 266 |

All three shuffled blocks are called "none", so no call rests on order-free features alone.

Where each mechanism misses, herbal A / stars B / balneological B (value, then the mechanism's
95% simulated range for stars B):

| Feature | Manuscript | Natural | Naibbe | Self-citation | Grille |
|---|---|---|---|---|---|
| word-order information, bits | 0.08 / 0.11 / 0.14 | below 0.23–1.41 | inside | inside | above −0.01–0.05 |
| near form in the line above | 20% / 22% / 32% | above 5–15% | inside, above in baln. | inside | inside, above in baln. |
| page vocabulary, bits | 0.12 / 0.14 / 0.14 | **inside** 0.10–0.80 | above −0.02–0.05 | **below** 0.45–4.17 | above −0.04–0.01 |
| adjacent word-length correlation | 0.11 / 0.20 / 0.15 | above | above −0.06–0.01 | inside | above |
| immediate repeats | 1.0% / 0.7% / 1.2% | above 0–0.2% | above 0–0.6% | inside | above in A and baln. |
| line-first gain, bits (not in the call) | 0.12 / 0.54 / 0.39 | above | above | above in B | above |
| line-last gain, bits (not in the call) | 0.06 / 0.27 / 0.30 | above | above | above in B | above |

1. **Natural language, Naibbe and the grille are each far from every block.** Their distances are
   7 to 19 times the nearest mechanism's. Naibbe misses on page vocabulary, length adjacency and
   repeats in all three blocks; the grille on order, page vocabulary and length adjacency.
2. **Self-citation is nearest everywhere and fits nowhere cleanly.** It matches order, local
   copies, length adjacency and repeats. It misses page vocabulary in all three blocks: its pages
   reuse their own words three to thirty times more than the manuscript's do.
3. **Herbal A passes by 1.2 distance units.** Read as "self-citation or an unmodelled process", at
   the edge of the family.
4. **The two Currier B blocks are "none of these".** Their line-edge effects are also outside
   every mechanism, including the self-citation variant with edge decoration.

## What it does and does not establish

- The manuscript's fingerprint is closest to a copy-and-alter process and incompatible with these
  implementations of the other three, at these parameter ranges.
- It is not fully reproduced by copy-and-alter either. Page-level vocabulary is the consistent
  gap: weaker than the copying generator's, and inside the range of natural language.
- `self_citation` and `grille` are our implementations of published descriptions. The published
  Timm sample is named correctly, but only half of it was held out and it comes from one setting.
- A mechanism call is not proof of mechanism, and none of this bears on meaning. A text with
  meaning could be produced by a process outside these four.
- The exploratory look of 30 November had already shown four of these features; the protocol
  discloses it. One machine, procedural blinding, no significance claims.

## Next

A copy-and-alter variant with a larger shared word pool across pages and native line-edge rules
would test whether the page-vocabulary and line-edge gaps close together. If they do not, the gap
is the lead: something sets page vocabulary at natural-language strength while word order stays weak.

## Records and reproduction

[Round-one protocol](../mechanism-tournament/PROTOCOL.md), [freeze](../mechanism-tournament/freeze.json),
[control](../mechanism-tournament/control.json). [Round-two protocol](PROTOCOL.md),
[freeze](freeze.json), [development](development.json), [control](control.json),
[results](results.json). Code: `voynich/mechanisms.py`, `experiments/mechanism_tournament_v2.py`,
`tests/test_mechanisms.py`.

```bash
.venv/bin/python -m unittest tests.test_mechanisms
.venv/bin/python -m experiments.mechanism_tournament_v2 develop   # about 8 minutes on 10 cores
```

`freeze`, `control` and `target` refuse to overwrite the committed records.
