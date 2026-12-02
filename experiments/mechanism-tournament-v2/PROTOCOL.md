# Mechanism tournament, round two: protocol

Declared 2026-12-02, after [round one](../mechanism-tournament/PROTOCOL.md) failed gate one and
before any round-two simulation. Binding from the committed `freeze.json`.

## What round one found

Gates two and three passed. Gate one failed: `natural` was called correctly in 83.5–90% of fresh
simulations (needed 90% in every shape). Every miss was a "none"; no natural text was called
another mechanism. The misses were Italian (18 of 31 in herbal A) and Old French: round one split
each sentence list in half, and the Italian list is historical prose followed by modern text, so
development and control saw different genres. The manuscript was not scored.

## One change

Plaintext is split by alternating blocks of 200 sentences: even blocks for development, odd blocks
for the control. The texts are disjoint and cover the same works. Control seeds are new
(20000–20199). All simulations are redrawn.

Everything else is round one's protocol, unchanged: the four mechanisms and their parameter
ranges (`voynich/mechanisms.py`, same file hash), the ten features, the decision rule, the texts
and their roles, the three gates with the amended gate two, the reading of a `self_citation` call
as "self-citation or an unmodelled process", the target outcomes and the shuffled control.

## Disclosures

- Round one's control simulations have been seen. For `self_citation` and `grille`, which use no
  plaintext, round two's control differs only by seed.
- The second half of the Timm sample and the Naibbe reference were scored once in round one (both
  named correctly). They are scored again here with refitted models; gate three is therefore a
  repeat, not a fresh test.
- Still no manuscript feature has been computed with this code. The exploratory values disclosed
  in round one stand.
