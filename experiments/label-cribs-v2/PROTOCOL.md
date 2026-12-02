# Label cribs, round two: protocol

Declared 2026-12-02, after [round one](../label-cribs/REPORT.md) and before any round-two pair was
scored. Binding from the commit that adds this file.

## Why a second round

Round one had three usable pairs. The per-folio notes on voynich.nu list more matches, and they
number each small plant with Petersen's fragment number. The ZL transcription carries the same
numbers on its labels, so a plant's label can be looked up instead of counted.

## Correction to round one

The lookup shows two of round one's five label assignments were wrong. They came from counting
plants along a row.

| Herbal page | Round one scored | Correct fragment | Status |
|---|---|---|---|
| f19r (good match) | f102v1.18, fragment 241 | 240, locus f102v1.17 | rescored here as fresh |
| f51r (poor match) | f99r.33, fragment 87 | 80, locus f99r.20 | rescored here as fresh |

Round one's f18v, f23r and f90v1 assignments agree with the fragment numbers. Its primary result
therefore rests on two valid pairs, not three.

## Pairs

Sources, downloaded 2026-12-02 from voynich.nu: quire 15 and quire 19 pages, and the old herbal
identification table (sha256 starting `25a8bb00`, `119fe32a`, `d0590a9e`).

| Fragment | Herbal page | Source wording | Set |
|---|---|---|---|
| 240 | f19r | "appears to be the same plant" | fresh |
| 80 | f51r | "shows some similarity" | fresh |
| 94 | f96v | "shows some similarity" | fresh |
| 95 | f44r | "shows some similarity" | fresh |
| 116 | f96v | "shows some similarity" | fresh |
| 133 | f13v | "shows some similarity" | fresh |
| 136 | f90v2 | "shows some similarity" | fresh |
| 225 | f36r | "shows some similarity" | fresh |
| 113 | f55r | "for root compare" (old table) | fresh |
| 110 | f90v1 | "cf." (old table) | seen in round one |
| 212, 213 | f18v, f23r | "appears to be the same plant" | seen in round one |

Not scored: fragments below 58 (the transcription gives them no number: 8, 11, 25, 26, 28, 31, 35,
40, 50, 52, 54, 56); fragments with no plant label (150, 155, 168, 188, 204, 205, 206, 209);
fragment 203 (its only label is typed as a jar label); fragment 217 (label unreadable); matches
whose herbal page is reserved (61 with f48r, 110 with f34v).

## Rule

Round one's rule, with two changes fixed here:

- A fragment's label is every plant-label locus whose `<!N>` comment carries its number.
- Chance is measured on the other non-reserved herbal pages of the matched page's Currier
  language (f55r is B; the rest are A).

**Primary:** exact word, the nine fresh pairs. A link is called if p ≤ 0.05.
**Secondary, reported only:** within one edit; all twelve pairs.

## Limits known in advance

- Eight of nine fresh matches are graded weaker than "same plant". If those drawings are not the
  same plant, their labels should not recur, and the test loses power.
- No hit decides nothing, as in round one. A hit shows a text–drawing link, not a meaning.
- The pharmaceutical labels were seen while mapping. No herbal text was compared with the nine
  fresh labels. One machine. Reserved pages not read.
