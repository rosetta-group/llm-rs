# Mechanism tournament: protocol

Declared 2026-12-02, before any development result. Binding from the committed `freeze.json`.

## Question

Which kind of text-generating process reproduces the statistical fingerprint of the Voynich text?
The language screen of 30 September assumed one process (the Naibbe cipher) and could not conclude.
This test compares four processes without decoding anything, and can answer "none of these".

**Mechanism:** a procedure that produces text. **Fingerprint:** ten statistics of a text that need
no key and no language. **Shape:** the page and line layout of a text, as token counts per line.

## Mechanisms

| Name | Process | Source |
|---|---|---|
| `natural` | running words of Latin, Old French, German, English or Italian | pinned UD corpora and historical prose |
| `naibbe` | Naibbe cipher of the same five languages; pairing 9–27, 56 or 78 cards, 0–10% spaces removed | published encoder, hash-checked |
| `self_citation` | copy an earlier word (line above, recent text, or anywhere) and alter it; otherwise a fresh word from a random three-slot grammar | our implementation after Timm and Schinner (2019) |
| `grille` | three random syllable tables read through a card with three holes; a new card when the table is exhausted or on each page | our implementation after Rugg (2004) |

Every simulation draws its parameters from the ranges in `voynich/mechanisms.py` and fills the exact
shape of the text it will be compared with.

## Fingerprint

`order` (bits per token saved by the previous token, minus the same for shuffled lines),
`copy_adjacent`, `copy_page`, `copy_other` (share of tokens with a form one edit away in the line
above, elsewhere on the page, on another page), `page_vocabulary`, `near_hapax`, `hapax_types`,
`length_adjacency`, `type_token`, `repeat`.

Line-position gains (`line_first`, `line_last`) are reported but do not enter the decision: any
mechanism could carry line-edge decoration.

## Decision rule

```text
for each shape: simulate 300 training + 200 calibration texts per mechanism (development seeds)
fit one Gaussian per mechanism on standardised features (covariance shrunk 0.3 to its diagonal)
nearest = mechanism with the highest Gaussian score
limit   = 97.5th percentile of calibration distances to their own mechanism
call    = nearest if the squared Mahalanobis distance to it is within its limit, else "none"
```

## Texts

| Text | Role |
|---|---|
| first half of the published Timm sample (blocks 0–19) | development |
| second half of the published Timm sample (blocks 20–39) | control |
| published Naibbe reference sample | control |
| Voynich herbal A, stars B, balneological B, ZL Eva, train and validation pages | target |

Development plaintext is the first half of each language's sentence list; the control uses the
second half and fresh seeds. The 30 reserved Voynich pages are never read. Tokens with `?` are dropped.

## Gates, on the control run

1. **Held-out accuracy.** Every mechanism is called correctly in at least 90% of 200 fresh
   simulations, in every scored shape. A "none" counts as wrong.
2. **Left-out mechanism.** With `natural` or `self_citation` removed from training, at least 80%
   of its fresh simulations are called "none", in every scored shape. For `naibbe` and `grille` the
   rate is reported, not gated (amendment below).
3. **Published samples.** The Timm control half is called `self_citation` and the Naibbe reference
   `naibbe`.

The manuscript is scored only if all three pass. Scored shapes: all except `timm_development`.

## Target outcomes

Each block gets one call: a mechanism, or "none of these". Reported with it: the distance to every
mechanism, each feature's place in each mechanism's simulations, and the same for the block with
its tokens shuffled. If a block and its shuffle get the same call, the call rests on features that
do not depend on order, and the report says so.

## Amendments during development, before the freeze

Development used synthetic text and the first half of the Timm sample only
([round one](development-round1.json), [round two](development.json)).

1. **Self-citation ranges widened.** Round one called the Timm development half "none": it had
   more non-local copies (32% same page, 20% other page) and fewer distinct forms than any
   simulation. Fresh-word probability was lowered to 0.005–0.3, alteration to 0.05–0.9, and
   copying from anywhere earlier raised to 0–0.6. Round two calls it `self_citation`, inside the
   simulated range on all ten features.
2. **Gate two narrowed, and the cost stated.** As first declared, gate two bound all four
   mechanisms. With the wider family, a left-out `naibbe` or `grille` text is called "none" only
   35–61% of the time; most of the rest is called `self_citation`. A left-out `natural` or
   `self_citation` text is called "none" 100% of the time. So:
   - a `natural`, `naibbe` or `grille` call, or "none", is read as stated;
   - **a `self_citation` call is read as "self-citation or an unmodelled process"**, because this
     family can absorb mechanisms it was not built to represent.
   This reading is fixed here, before the control and before any manuscript feature exists.

## Disclosures and limits

- An exploratory, unregistered look at the non-reserved pages on 2026-11-30 gave rough values of
  four of these features (order 0.20, first-word gain 0.24–0.42, near-copy 24% / 20% / 12%, page
  gain 0.12). The self-citation ranges were widened after seeing that the first draft copied far
  more than any real sample. No manuscript feature has been computed with this code.
- `self_citation` and `grille` are our readings of published descriptions, not the authors' code.
  A "none" call rejects these implementations within these parameter ranges, not the ideas.
- A mechanism call is not a proof of mechanism and says nothing about meaning.
- One machine, procedural blinding. No significance claims.
