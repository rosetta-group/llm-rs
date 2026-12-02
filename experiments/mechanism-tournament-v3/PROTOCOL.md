# Mechanism tournament, round three: protocol

Declared 2026-12-02, after [round two](../mechanism-tournament-v2/REPORT.md) was scored and before
any round-three simulation at a scored shape. Binding from the committed `freeze.json`.

## Question

Round two left two gaps between the manuscript and the copy-and-alter family: pages reuse their
own words far less than the generator's pages do, and line-edge effects in Currier B fit nothing.
Does one wider copying family, with a shared word pool and line-edge marks, close both gaps in
all three blocks at once?

## Changes from round two

1. **`copying` replaces `self_citation`** (`voynich/mechanisms_v2.py`). Copying from anywhere
   earlier in the text now has probability 0–0.95 (was 0–0.6). The first and last word of a line
   receive a mark at a rate of 0–0.8 each (off in a quarter of texts); marks are not copied onward.
2. **Line-position gains enter the decision.** Twelve features instead of ten.
3. **Control seeds are new** (30000–30199). Plaintext split as in round two.

Unchanged: `natural`, `naibbe` and `grille`, the decision rule, the texts and roles, the shuffled
control, and the reading of a copying call as "copying or an unmodelled process".

## Gates, on the control run

1. Every mechanism named in at least 90% of 200 fresh simulations, in every scored shape.
2. With `natural` or `copying` left out of training, at least 80% of its fresh simulations are
   called "none". For `naibbe` and `grille` the rate is reported.
3. The Timm control half is called `copying` and the Naibbe reference `naibbe`.

## Outcomes, fixed now

| Result on the three blocks | Reading |
|---|---|
| all three called `copying` | a shared pool and line-edge marks are enough to reproduce the fingerprint; copying, or an unmodelled process, is not excluded for any block |
| some called "none" | those blocks keep a gap; the report names the features outside the range |
| a shuffled block called `copying` | the call does not depend on order for that block, and is discounted |

## Disclosures

- **The generator was built after seeing the manuscript's values** for all twelve features in
  round two. Its ranges were set to include weak page reuse and strong line-edge effects on
  purpose. A `copying` call is therefore a statement that such a process can reach the
  fingerprint, not a prediction confirmed blind. The 30 reserved pages remain unread and are the
  only blind text left.
- A wider family absorbs more. The left-out rates for `naibbe` and `grille` are expected to fall
  below round two's 35–61%.
- The Timm control half and the Naibbe reference are scored for the third time.
- One smoke test of the generator ran before this protocol, on an artificial 30-page shape.
