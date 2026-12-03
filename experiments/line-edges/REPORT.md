# Line-edge words: the line position changes letters, not vocabulary

3 December 2026. Exploratory, not pre-registered. Non-reserved pages only; the six spent stars B
pages are excluded too. Code: `experiments/line_edges.py`; numbers: [results.json](results.json).

## What was done

- Counted every word at the start of a line, at its end, and in the middle. Paragraph-opening
  lines were set apart, because they start with the large gallows letters.
- Flagged words that sit at an edge more often than chance (binomial test, false discovery rate 1%,
  words seen at least 8 times).
- Checked whether the flagged words also occur mid-line, and whether they look like an ordinary
  mid-line word with one letter added.

## Result

| | Currier A | Currier B |
|---|---|---|
| Words tied to line start | 6 of 180 tested | 20 of 292 |
| Words tied to line end | 7 of 176 | 16 of 307 |
| Tied words that never occur elsewhere | 1 (`ychor`, 13 times) | 1 per edge |
| Line-first words starting s-, d-, y-, t- or p- (middle of line) | 49% (24%) | 62% (12%) |
| Line-last words ending in -m (middle of line) | 10% (1.7%) | 18% (0.6%) |

1. **Almost every edge word also occurs mid-line.** Only one word per list is edge-only. In
   Currier B, `daiin`, `saiin`, `sol` and `sar` start lines often but are also common inside them.
2. **The effect is in the letters.** A line in Currier B starts with s-, d-, y-, t- or p- five
   times more often than a word inside the line does. It ends in -m thirty times more often.
3. **Edge words look like middle words plus a letter.** `dshedy` (22 at line start, 1 in the
   middle) is `shedy` (303 in the middle) with d- in front; `saiin` is `aiin` with s-. 89% of
   line-first s-/d-/y- words leave a mid-line word when the first letter is removed. But 89% of
   mid-line s-/d-/y- words do too, so this does not show that a letter was added at the edge.
4. **-m endings pair with ordinary endings.** 78% of line-final -m words in both languages have a
   mid-line partner with -l, -r, -n, -in, -iin, -y or -dy in place of the -m (`otam` and `otal`).

## Reading

The line edge picks word forms by their first and last letters. It does not bring in a separate
vocabulary. This fits round three's edge marks, which add a letter at the edge, and it fits a
scribe choosing among existing forms by their shape. These counts cannot tell the two apart.
It also fits a text where line breaks are part of the encoding, so a line is not a free-running
stretch of a sentence.

## Follow-up: what line-final -m stands in for

Same day, same pages, also exploratory. Code: `experiments/line_final_m.py`; numbers:
[final-m.json](final-m.json). Words ending in a + m, l, r, n, in, iin or iiin were split into stem
and ending (`otam` = `ot` + `am`). The last word of each line of three or more words was compared
with the middle words.

Line-final a-words in Currier B, against what the mid-line mix of endings predicts:

| Ending | Mid-line | At line end | Expected at line end | Change |
|---|---:|---:|---:|---:|
| -am | 69 | 287 | 11 | +276 |
| -ar | 1,233 | 85 | 192 | −107 |
| -aiin | 1,389 | 120 | 216 | −96 |
| -ain | 866 | 79 | 135 | −56 |
| -al | 831 | 107 | 129 | −22 |

1. **-am does not replace one ending.** At the line end it takes tokens from all four common
   endings, roughly in proportion to their mid-line frequency. -ar loses a little more than its
   share (38% of the loss against 28% of the mid-line tokens), -al much less (8% against 19%).
   Currier A shows the same pattern at a smaller size: -am +61, -aiin −44, -ar −27, -al −6.
2. **Its stems are not a random draw of mid-line stems.** The stem mix of line-final -am words
   differs from the mid-line mix more than same-size random draws do (Currier B p < 0.001,
   Currier A p = 0.015). Bare `am` (37) and `dam` (20) lead in B. Other line-final a-words also
   differ from the middle, but less (distance 0.36 against 0.42).
3. **The stems are not shorter.** Mean stem length is 2.6 letters for line-final -am, 2.3 for
   other line-final a-words and 2.2 mid-line in Currier B. A line-filling short form does not
   explain it.

**Reading.** -m behaves like a line-end variant open to most a-words, not a one-for-one swap of
one ending. That matches round three's edge marks and a rule tied to line position, and it is
hard to square with ordinary word inflection, where the ending would carry grammar and would
not follow the line break.
