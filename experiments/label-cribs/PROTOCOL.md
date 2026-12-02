# Label cribs: protocol

Declared 2026-12-02, before any matched pair was scored. Binding from the commit that adds this file.

## Question

Does the label beside a small plant in the pharmaceutical section recur in the text of the herbal
page that draws the same plant? A copying process predicts recurrence on the label's own page. It
does not predict recurrence on a distant page chosen by the drawing.

**Crib:** a piece of text whose meaning is known in advance. Here, a label taken to name a plant.

## Pairs

From Stolfi, [Repeated plant drawings](https://ic.unicamp.br/~stolfi/voynich/Notes/091/report/report_091.html)
(downloaded 2026-12-02, sha256 `42352c0a…4c8034`). The list has nine good herbal–pharmaceutical
matches and two poor ones. Stolfi gives each small plant as row:plant on its page.

| Herbal page | Small plant | Grade | Label locus | Status |
|---|---|---|---|---|
| f18v | f102r2 3:1 | good | f102r2.21 | scored |
| f23r | f102r2 3:2 | good | f102r2.22 | scored |
| f19r | f102v1 2:3 | good | f102v1.18 | scored |
| f51r | f99r 3:1 | poor | f99r.33 | scored, secondary |
| f90v1 | f99v 3:2 | poor | f99v.27 | scored, secondary |
| f1v, f37v | f102r1 3:2, 3:1 | good | none | plant has no label |
| f32v, f47v | f102r2 1:2, 1:1 | good | none | plant has no label |
| f48r, f48v | f89v3 3:4, 1:5 | good | not looked up | herbal page is reserved |

Label loci were assigned by counting plant labels left to right in the transcription's row, the
jar label excluded. This was done from the transcription and the Grove/Stolfi catalogue, not from
the images, and is an assumption.

## Rule

```text
for each scored pair:
    hit    = the label's word is on the matched herbal page (ZL Eva, tokens with ? dropped)
    chance = (other non-reserved herbal A pages holding the word + 1) / (those pages + 1)
p = probability of at least the observed number of hits, each pair hitting at its own chance
```

- **Primary:** exact word, three good pairs. A link is called if p ≤ 0.05.
- **Secondary, reported only:** word within one edit; all five pairs.

## What development showed

Run on the 176 plant labels with no listed match, against the 85 non-reserved herbal A pages
([development.json](development.json)). A label's exact word is on a given herbal page 7% of the
time on average, but the median label is on none of them (120 of 176). Within one edit: 24%.

## What the test can and cannot decide

- With three pairs, one exact hit on a rare label gives p ≈ 0.035. Two hits decide for any label.
- No hit decides nothing. If a true name recurred on its page half the time, three misses would
  still happen one time in eight. A miss is reported as "no link found", not "no link".
- A hit would show a text–drawing link. It would not show what any word means. A scribe copying
  a drawing with its page open could also copy a word.

## Disclosures

- The labels on the matched pharmaceutical pages were seen while assigning loci. No herbal page
  text was compared with them.
- No simulated control was run: with three pairs the test is a count against measured chance.
- One machine. The 30 reserved pages were not read.
