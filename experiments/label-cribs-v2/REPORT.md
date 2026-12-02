# Label cribs, round two: no plant label recurs on its matched herbal page

2 December 2026. [Protocol](PROTOCOL.md) committed before scoring (`b5195a0`). The 30 reserved pages
were not read. No Voynich text was decoded.

## What was done

- Took the herbal–pharmaceutical plant matches noted on voynich.nu, which number each small plant.
- Looked up each plant's label by that number in the ZL transcription.
- Checked whether the label is written on the matched herbal page, against chance measured on the
  other herbal pages of the same Currier language.

## Why

[Round one](../label-cribs/REPORT.md) had three pairs, too few to decide. The lookup also showed
two of its label assignments were wrong.

## Result

| Fragment | Herbal page | Match grade | Label | On matched page | Within one edit | Chance, exact / near |
|---|---|---|---|---|---|---|
| 240 | f19r | same plant | `loralody` | no | no | 1% / 1% |
| 80 | f51r | similar | `oaro` | no | no | 1% / 7% |
| 94 | f96v | similar | `tolsasy` | no | no | 1% / 1% |
| 95 | f44r | similar | `otoldy` | no | no | 6% / 15% |
| 116 | f96v | similar | `sochorcfhy` | no | no | 1% / 1% |
| 133 | f13v | similar | `opchor` | no | no | 4% / 38% |
| 136 | f90v2 | similar | `ykchochdy` | no | no | 1% / 1% |
| 225 | f36r | similar | `sarol` | no | no | 1% / 4% |
| 113 | f55r | compare | `doldam` | no | no | 4% / 4% |

1. **Primary test: 0 exact hits in 9 fresh pairs.** No link is called.
2. **0 near hits either.** Chance alone predicts about 0.7.
3. **All valid "same plant" pairs across both rounds miss:** fragments 212, 213 and 240, exact
   and near. These three labels are on no other herbal A page.
4. **One hit among the pairs seen in round one, and it is chance.** Fragment 110 carries three
   words; `chor` is on f90v1 and on 77% of herbal A pages. All twelve pairs: p = 0.81.

## What it does and does not establish

- In 11 single-label pairs across two sources, no plant label is on the herbal page proposed for
  the same plant, even allowing one changed letter.
- If a label were a plant's name and the herbal page used that name half the time, three misses
  on the "same plant" pairs would happen one time in eight. With the eight weaker matches the
  odds depend on how many are truly the same plant, which is unknown.
- So a strong, regular link is unlikely; a weak or occasional one is not excluded.
- The result is what copying predicts. It is also what a text predicts in which the small-plant
  label and the herbal page name different things (a part, a preparation, a property).
- Twenty matches could not be scored: no fragment number in the transcription (12), no plant
  label (8). Two more have reserved herbal pages.

## Next

The label route is used up with the matches in hand. The remaining blind text is the 30 reserved
pages: the copying family fitted in round three of the tournament could be scored on them once.

## Records and reproduction

[Protocol](PROTOCOL.md), [results](results.json). Code: `experiments/label_cribs_v2.py`.
`target` refuses to run again.
