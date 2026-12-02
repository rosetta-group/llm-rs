# Label cribs: no link found, and the test was too small to rule one out

2 December 2026. [Protocol](PROTOCOL.md) committed before scoring (`7d83fea`). The 30 reserved
pages were not read. No Voynich text was decoded.

## Correction, same day

[Round two](../label-cribs-v2/REPORT.md) looked labels up by fragment number and found two wrong
assignments below: f19r belongs with `loralody` (not `opchdard`) and f51r with `oaro` (not `okos`).
The primary result rests on two valid pairs. Both corrected pairs were rescored in round two and miss.

## What was done

- Took Stolfi's list of plants drawn twice: once small in the pharmaceutical section, once full
  page in the herbal section.
- Checked whether the label beside the small plant is written on the matched herbal page.
- Measured chance from the same label's presence on the other 84 non-reserved herbal A pages.

## Why

Copying explains a word recurring near itself. It does not explain a label recurring on a distant
page picked by its drawing. A hit would have been evidence that words follow pictures.

## Result

| Herbal page | Small plant | Grade | Label | On matched page | Within one edit | Other herbal A pages with the word |
|---|---|---|---|---|---|---|
| f18v | f102r2 3:1 | good | `koldarod` | no | no | 0 of 84 |
| f23r | f102r2 3:2 | good | `odalydary` | no | no | 0 of 84 |
| f19r | f102v1 2:3 | good | `opchdard` | no | no | 0 of 84 |
| f51r | f99r 3:1 | poor | `okos` | no | yes | 1 of 84 |
| f90v1 | f99v 3:2 | poor | `otal` | no | yes | 8 of 84 |

1. **Primary test: 0 hits in 3 good pairs.** No link is called.
2. **Secondary: 2 near hits in 5 pairs, p = 0.25.** Both are short labels on poor matches, where a
   one-edit neighbour is on 39% and 59% of herbal pages by chance.
3. **The three good labels appear on no herbal A page at all,** exact or within one edit. They are
   words used once, as labels.

## What it does and does not establish

- It is "no link found", not "no link". With three pairs, a name that recurred on its page half
  the time would still miss all three one time in eight.
- Only 3 of Stolfi's 9 good matches could be scored: four small plants have no label and two
  herbal pages are reserved.
- Label loci were assigned by counting labels in the transcription's row, not from the images.
- The result is what copying predicts, and also what a text predicts in which a plant's label is
  not repeated in its description.

## Next

A larger match list is needed for a decision. The per-folio notes on voynich.nu propose more
herbal–pharmaceutical matches; using them needs a new download and a new protocol.

## Records and reproduction

[Protocol](PROTOCOL.md), [development](development.json), [results](results.json). Code:
`experiments/label_cribs.py`. `development.json` uses add-one chance rates; the protocol's "120 of
176 labels on no herbal page" is the raw count.

```bash
.venv/bin/python -m experiments.label_cribs develop
```

`target` refuses to run again.
