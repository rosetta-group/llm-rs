# The Voynich track: what was done, what was found, what it means

Status on 2026-09-25. This document summarises the whole Voynich effort in this repository. Every
number comes from a frozen, linked record. The [research log](../RESEARCH_LOG.md) is the full
chronology, the [results table](RESULTS.md) lists every result, and the [glossary](GLOSSARY.md)
defines terms.

A shorter [research synthesis](VOYNICH_PROGRESS.md) connects this history to the latest
rejection tests and eight-language comparison.

**Headline.** No Voynich word, passage or language has been identified, and no claim of one is made.
What exists is a validated decoding method for one candidate cipher family (Naibbe), tested on sealed
Italian text. It now recovers about **98% of letters** from ciphertext alone, on sealed 20,800-letter
historical passages. It also has three checks that any Voynich claim must pass, two of which the
Naibbe hypothesis only partly passes.

---

## 1. The problem and the rules of evidence

The Voynich manuscript is an early-15th-century book in an unknown script. There is no answer key:
nobody knows a single word for certain. So every method here follows the same rules.

- **Validate where the answer is known.** Methods are developed on synthetic ciphertext made from real
  text, then tested on **sealed** passages. The originals stay hidden until predictions are saved.
- **Declare before running.** Each experiment commits its protocol, settings and pass mark before any
  result exists. Failures are kept as failures, and a result just short of its bar is a miss.
- **Keep development and test apart.** Development texts are reused; test passages are used once and
  then released and excluded. Leakage found after grading is corrected in the record (see §6).
- **Never score the reserved Voynich pages.** The final-test pages of the manuscript have never been
  scored. The "Voynich mechanism test" stays closed until a recovery gate is met.

**Recovery gate:** 1% character error (CER) and 10% word error (WER) on a sealed case.

**Metrics:**
- **BPC:** bits per character, for prediction; lower is better.
- **CER / WER:** edit distance per letter or per word, against the hidden original.

---

## 2. Tracks at a glance

| Track | Status | One-line finding |
|---|---|---|
| Prediction with language models | closed | Voynich is predictable, but every gain also appears on shuffled and synthetic controls |
| Corpus statistics | complete | Word lengths cluster, which rules out plain spaced substitution; the language is not identified |
| Text–image association | parked | No association beyond scribe hand and layout; annotation pilot awaits human review |
| Cipher recovery (Naibbe) | active | From 300%+ CER to 1.83% on sealed text; gate not met |
| Mechanism checks on the Voynich text | active | Near-duplicate words point to a mechanical process; Naibbe fits only with heavy letter pairing |

---

## 3. Prediction (closed)

Qwen 1.7B and 8B were adapted with LoRA to predict Voynich characters, on fixed page splits with
controls. Small GRU and transformer models were trained from scratch for comparison.

| Result | Number | Record |
|---|---|---|
| Frequency baseline / best copy baseline | 4.245 / 2.699 BPC | [RESULTS](../experiments/RESULTS.md) |
| Qwen 1.7B adapters, 5 seeds | 2.483 BPC (SD 0.002) | [REPLICATIONS](../experiments/REPLICATIONS.md) |
| Outer vs random layers | 2.4819 vs 2.4828 | [LEARNING_CURVES](../experiments/LEARNING_CURVES.md) |
| Qwen 8B vs 1.7B | 2.469 vs 2.477; the interval crosses 0 | [CLOUD_RESULTS](../experiments/CLOUD_RESULTS.md) |
| Character GRU from scratch, 3 seeds | 2.332 BPC | [CHARACTERS](../experiments/CHARACTERS.md) |
| Same gains on shuffled, Timm and Naibbe controls | yes | [report](../experiments/report-completed/REPORT.md) |
| Matched-context retraining, 18 runs | intact gain 0.123 vs shuffled 0.137 BPC | [report](../experiments/report-matched/REPORT.md) |

**What it means:** prediction measures structure, not meaning. A small model beats the pretrained one.
Pretraining on real languages does not help. The track closed on 2026-09-21.

---

## 4. Corpus statistics and text–image work

- **Word-length adjacency** ([report](../experiments/language-comparison/REPORT.md)): Voynich gives
  +0.218 (v101) and +0.169 (EVA); 11 natural languages give −0.18 to +0.07. This rules out plain
  substitution of a European language that keeps its word spaces. It does not identify the text.
- **Image association** ([pilot](../experiments/association/REPORT.md),
  [complex](../experiments/association-complex/REPORT.md),
  [domains](../experiments/image-domains/REPORT.md)): no signal beyond scribe hand and layout. Picture
  type, hand and quire move together in this manuscript. A 24-panel
  [object–relation pilot](../data/folios/object-pilot/REPORT.md) exists as AI development annotations.
  Independent human review is still pending.

---

## 5. Cipher recovery: the Naibbe benchmark

### Why Naibbe

Naibbe (Greshko 2025) is a published cipher that turns Latin or Italian letters into Voynich-like
glyph strings. Each letter, or each pair of letters, becomes one of several glyph strings, chosen by
drawing cards. It reproduces many of the manuscript's statistics, so it is a demanding, realistic
test cipher.

### Setup

The solver gets the ciphertext and a character model of Italian. It gets no codebook, no key and no
paired examples. Each passage is encrypted with a fresh hidden letter permutation and a fresh Naibbe
seed.

### The decoding method, as it now stands

```
joint EM over hidden splits and letters  (thresholds scaled with √length)
usage pruning, joint EM again
lexicon repair: drop bigram concatenations, admit complements of known halves
refine the key (iterated local search)
repeat 2×: context reparse of every token (5-gram beam, width 128) → refit the key
lexical polish of the key
word segmentation with the v3 segmenter (letter-level unknown-word model)
```

### Sealed results, in order

| Round | Change | Letters per case | CER | WER | Record |
|---|---|---:|---:|---:|---|
| Standard methods | MDL, Nuhn beam, BK&K HMM | 1,200–1,800 | 300%+ | — | [report](../experiments/standard-decipherment/REPORT.md) |
| One | joint EM over splits and letters | 5,200 | 33.5% Dante | 87% | [report](../experiments/joint-recovery/REPORT.md) |
| Two | + usage pruning, + Petrarca verse prior | 5,200 | 10.3% Dante | 60% | [report](../experiments/joint-recovery-v2/REPORT.md) |
| Three | + lexical polish | 5,200 | 10.5% Dante | 56% | [report](../experiments/joint-recovery-v3/REPORT.md) |
| Four | + lexicon repair | 5,200 | 5.7% Dante | 45% | [report](../experiments/joint-recovery-v4/REPORT.md) |
| Five | + v3 segmenter (paired) | 5,200 | 5.63% | 45.8% → **41.5%** | [report](../experiments/joint-recovery-v5/REPORT.md) |
| **Six** | + √-scaled thresholds, + context reparse with key refit (paired) | 20,800 | 3.85% → **1.83%** | 34.1% → **26.8%** | [report](../experiments/joint-recovery-v6/REPORT.md) |

Round six's valid cases are two Dante and two Compagni passages; all four improve. Its two modern cases
were invalid (§6). No case has met the gate. The best historical case was 1.52% CER.

### How each improvement was found: the development chain

| Step | Finding | Record |
|---|---|---|
| Search, not scoring | the true key scores best under every objective; only EM reaches it | [dev](../experiments/joint-development/REPORT.md) |
| Length is a hard limit | 77% CER at 1,300 letters, 4.6% at 2,600, 3.2% at 5,200 with true splits | same |
| The lexicon limits parsing | with the true piece list, the same EM reaches 97% agreement and 0.5% CER | [dev](../experiments/joint-development-v4/REPORT.md) |
| Longer text helps up to a point | mean CER 5.62% → 3.39% → 4.18% at 5,200 / 10,400 / 20,800 letters; false pieces explode at 20,800 | [dev](../experiments/length-scaling/REPORT.md) |
| Thresholds must scale with length | linear scaling fails (5.14%); √ scaling gives 3.19% / 3.25% | [dev](../experiments/length-scaling-v2/REPORT.md) |
| Context reparse must refit the key | fixed-key version rejected (−0.29 points); with refit, 1.79% at 20,800 | [dev](../experiments/length-scaling-v3/REPORT.md) |
| False pieces become harmless | pruning them (178–200 → 3–6) moves CER only 1.79% → 1.63% | [dev](../experiments/length-scaling-v4/REPORT.md) |
| Missing pieces are the bottleneck | 33–38 true pieces are still absent after all repairs | same |

### Word segmentation (letters to words)

Correct letters still leave word boundaries to guess, because the ciphertext has no reliable spaces.

| Step | Finding | Record |
|---|---|---|
| Audit | even perfect letters give 15.3% WER on historical prose, 28.5% on Petrarca | [audit](../experiments/segmentation-audit/REPORT.md) |
| Diagnosis | 83–90% of wrong spaces fall inside words missing from the lexicon; a flat unknown-word penalty always loses to a split | [diagnosis](../experiments/word-segmentation-v3/REPORT.md) |
| **v3 segmenter (adopted)** | letter-level spelling model for unknown words; fresh Compagni WER 24.0% → 17.5%, transfer passed | [fresh test](../experiments/word-segmentation-v3-fresh/REPORT.md) |
| v4 (not adopted) | historical spelling mix; fresh Sacchetti 8.82% → 6.87%, 0.05 points short of its bar | [fresh test](../experiments/word-segmentation-v4-fresh/REPORT.md) |

### Negative results, kept on purpose

| Candidate | Outcome | Record |
|---|---|---|
| Verse word model for the segmenter | Villani 28.4% → 27.3%, below the 3-point bar | [report](../experiments/word-segmentation-v2/REPORT.md) |
| Self-inclusive glue test | CER 35–87%; it also dropped true one-letter pieces | [report](../experiments/length-scaling-v3/REPORT.md) |
| v3 cost inside polish | CER worse in 5 of 8 cases; the gain was segmentation only | [report](../experiments/joint-recovery-v5/REPORT.md) |
| Linear threshold scaling | loses rare true pieces; 5.14% | [report](../experiments/length-scaling-v2/REPORT.md) |
| Context admission of rare pieces | about 1,000 admitted, 2–3% true; CER tripled | [report](../experiments/length-scaling-v5/REPORT.md) |

---

## 6. Corrections recorded after grading

- **ParTUT train is ISDT training text.** 1,753 of its 1,781 sentences appear verbatim in UD_Italian-ISDT
  train, which fits the character prior and the segmenter. The modern cases of round six and of the v4
  segmentation test are therefore invalid. A 20-word overlap check missed them because most of these
  sentences are shorter than 20 words ([audit](../experiments/partut-overlap-audit.json)). Round six is
  reported on its four historical cases. The earlier v3 test's modern half overlaps ISDT test and dev,
  not train; this is a caveat, not leakage. **New rule:** reject any sentence found verbatim in a fitting
  corpus, whatever its length.
- **Villani rubrics.** Chapter headings survived extraction in the v2 test, 2.24% of words
  ([report](../experiments/word-segmentation-v2/REPORT.md)). A rubric-free extractor followed.
- **Commit order.** Round six's freeze and v4's development record were committed a moment out of
  order, both before any passage existed. The hashes match and the reports say so.

**Fresh modern text now:** UD_Italian-PUD, 1,000 news and Wikipedia sentences. None is verbatim in, or
shares an 8-word run with, any corpus used so far ([manifest](../experiments/modern-fresh-sources.json)).

---

## 7. Checks on the Voynich text itself (no decoding)

### Which language? A control first

Should the manuscript be decoded against an Italian prior? Not by default. A
[language-ID control](../experiments/language-id/REPORT.md) encrypted known Latin, Old French, German,
English and Italian with Naibbe, and decoded each under all five priors, which were fitted on equal
amounts of text. The true language fit best **5 of 5** times, by 0.75–1.33 bits per letter. So the
pipeline can compare candidate languages without assuming one. That doesn't make any of these five the
manuscript's language.

### Rejection and transfer with a fixed key

The [control screen](../experiments/rejection-transfer-v2/REPORT.md) asks whether the
five-language decoder can answer "none of these" and apply a learned key to a fresh
passage without changing it. Each shuffled or copy/mutate control gets its own full
five-prior search. Removing the true language supplies a third, paired negative.

On the first three fresh pairs, the true language wins both rankings in 3/3 cases.
The fixed rule accepts Italian and Latin, but rejects English solely because its
fit excess is 0.584 bits per letter against the 0.50 ceiling. English transfer excess
is 0.374, with 6.91% character error; Italian and Latin transfer errors are 5.85% and
9.37%. Thus the English false rejection is a score-calibration problem on this case,
despite its key transferring. This does not establish a calibrated alternative rule.

The [first attempt](../experiments/rejection-transfer/REPORT.md) stopped because three
wrong-language refinements hit their caps. Its already graded passages were excluded
before the fresh resource-repair freeze. Both attempts retain their original records;
the cap stop is not counted as a correct rejection. See the new report for actual
negative denominators, resource accounting and limits. No manuscript text was used.

### Three development follow-ups completed

The [follow-up report](../experiments/rejection-followups/REPORT.md) records three
changes tested on released cases. Removing only the fit-excess ceiling makes the
candidate accept 3/3 genuine ciphers, versus 2/3 for the original rule. It retains
language agreement, both margins, transfer-score, coverage and cap requirements.

Three new controls preserve each passage's exact token frequencies but favor local
copying. All three are rejected without caps, with 98.47–98.64% transfer coverage;
their best transfer excesses are 3.000, 2.999 and 3.137 against the 0.50 ceiling.
Their rejection therefore survives removal of the earlier missing-piece weakness.
The old Latin mutation control remains inconclusive; it was not reclassified.

A new refiner bounds candidate-key memory and scores only affected n-grams for
one-letter changes, rechecking close minima with the old full objective. On the
released copying fixture, a warmed exhaustive swap batch falls from 4.817 to 0.155
seconds (31.1×), with the same winning swap and exact score. Peak worker RSS falls
from 1,694 to 331 MiB. Chunking alone saves memory but is slightly slower here.
The complete stronger-control run uses 15 fits and 1.028 fit-worker hours; this is
not a matched end-to-end speed comparison. All 180 tests and saved-key replays pass.

These are three shared development blocks, not fresh confirmation. The
[costed confirmation proposal](../experiments/rejection-followups/CONFIRMATION_PLAN.md)
requires new sources/keys and a work-budget audit. A 90-block design would require
1,800 fits: about 123 fit-worker hours at the measured copying-control cost, before
allowances for harder inputs. No such study or manuscript run was started.

### Historical language coverage

The [coverage pilot](../experiments/language-coverage/REPORT.md) adds Old Catalan and
broadens Latin with legal charters and German with Middle High German prose. Eight
models use exactly 400,000 letters each; a fixed five-language baseline and six-language
expanded system decode the same three fresh 5,200-letter passage pairs.

The baseline ranks Old French first on both passages in all three cases, but rejects
all three. The expanded system ranks the correct language first on both passages in
3/3 cases. German transfer character error falls from 45.69% to 12.48%; Latin from
12.37% to 6.69%; Catalan transfer error is 9.27%. Only Latin passes the unchanged
acceptance rule. German transfer excess is 0.745 against a 0.50 ceiling; Catalan's
is 0.860 and its fit margin is 0.148 against a 0.25 minimum. All three omitted-language
cases reject, with no compute caps. The feasibility target therefore fails.

Correct German and Catalan transfer plaintexts have excesses of 0.190 and 0.150 in
post-run diagnostics. The models can score the real text; recovery errors remain a
specific next target. This does not justify loosening thresholds on these same cases.
The run used 24 fits and 1.386 worker-hours. All 189 tests pass; eight prior rebuilds,
six encryptions and 24 fixed-key transfers reproduce. Catalan uses one chronicle;
Latin charters are not medical prose; three keys do not establish an error rate.
Neither the manuscript gate nor reserved Voynich text was used or changed.

### Old Czech and Old Occitan added

The [eight-language extension](../experiments/language-expansion/REPORT.md) adds
Old Czech and Old Occitan, each trained on 400,000 letters across four works, with
20,000 calibration letters across two other works. Czech uses DIAKORP's medieval
texts, including medicine; Occitan uses COMETA. Six existing models reproduce exactly.

Two new independent-key pairs each use different works for fit and transfer. Both
true languages win both rankings. Czech passes with **5.54%** transfer character
error. Occitan has **15.19%** error and narrowly fails the unchanged acceptance
ceiling: transfer excess **0.525 > 0.500**. Both true-language omissions reject.
The overall feasibility target fails; no thresholds or passages were changed.

Correct Occitan transfer plaintext has excess **−0.139** in post-run diagnostics;
recovery adds **0.664** bits per letter. This supports recovery development on the
released cases, followed by fresh confirmation. It does not justify a threshold
relaxation. All 16 fits completed without caps in **0.966 worker-hours**. All 194 tests
pass; eight priors, four encryptions and 16 transfers reproduce. Source accents and
some letters are merged by the fixed alphabet. There is no fresh retention test for
the earlier six languages, and no Voynich language inference.

### Near-duplicate words: a mechanical signature

A **near-hapax** is a word seen once that is one glyph away from a word seen at least 5 times.
Measured on training pages in 10,000-token windows
([suspects](../experiments/voynich-suspects/REPORT.md)):

| Source | Near-hapax share of tokens |
|---|---:|
| Voynich v101 / EVA | **12.2% / 8.3%** |
| Naibbe (published sample) / Timm–Schinner generator | 5.9% / 5.6% |
| Old French, Finnish, German, Italian, Latin | 1.2–2.2% |

Cleaning the transcription does not remove this: merging uncertain spaces and dropping disputed lines
gives 12.0% and 7.8%. Agglutinative Finnish does not produce it. Mechanical processes do. So the excess
points to a cipher-like or generated text, not to transcription errors or rich morphology. It is not
proof of either.

### Can Naibbe produce it?

A [90-setting grid](../experiments/naibbe-near-duplicates/REPORT.md) over plaintext language, letter
pairing, deck size and space removal:

- **Only heavy pairing matches.** Naibbe reaches the EVA figure (8.33%) only when 75% of letters are
  encrypted in pairs (RESPACING 9); the published setting pairs 53%. The best setting gives 9.36%.
- **It never reaches the v101 figure** of 12.2%.
- **A second statistic disagrees.** At the matching settings, hapax forms are 55–62% of distinct forms,
  against 71% in the manuscript.
- **The decoder does worse there.** On heavily paired development text, the method gets 3.30% CER,
  against 1.79% at the published setting ([report](../experiments/length-scaling-v4/REPORT.md)).

### Transcription suspects

A ranked list of 164 likely misreadings is ready for review against the scans, with the top 50 given as
folio loci (for example `dairn`/`daiin` at f102v1.8). 447 of 2,878 lines differ in word count by 2 or
more between v101 and EVA. These form an exclusion set for robustness checks.

---

## 8. Key recovery confirmed, then applied to the manuscript (25–30 September 2026)

One week of work took the language screen from a development result to two fresh confirmations,
found and fixed a scoring bug, exhausted four decoder changes, tested the Voynich-like pairing
setting, and ran the screen once on the manuscript's non-reserved pages. Every step has its own
protocol and report; this section is the connected account.

**Language screen:** fit a key on one passage under each candidate prior, decode a second passage
with the sealed key, accept a language only if it wins both passages by 0.25 bits per letter, its
transfer excess is at most 0.50, coverage is at least 0.95 and no cap was hit (`decide_transfer`).
**Transfer excess:** decoded bits per letter on the second passage minus the prior's calibration
score. **Decoding cost:** transfer excess of the decoded text minus that of the true text.
**Fresh confirmation:** new works, new keys, protocol frozen and committed before any draw, one
run, every failure kept. **Released:** used once in a sealed test, then excluded from all future
hidden tests and available for development.

### Whole-token admission fixes the rare-piece bottleneck (development)

The five released language cases (Catalan, German, Latin, Czech, Occitan) were re-fitted with one
true ingredient at a time. With the true fit-passage key every case passes transfer (excess −0.14
to 0.26); with the true piece lexicon four of five pass; removing the spurious pieces alone helps
little. So the missing pieces carried the error, and they were mostly one-letter whole tokens seen
1–6 times, below the candidate minimum of 6, each also splittable into two known pieces.

`voynich/whole_admission.py` admits such a token as a one-letter piece when a leave-one-out context
test passes: the letter for each occurrence is chosen from the other occurrences only, every
occurrence counts, and the total saving must exceed $6 + \log_2(\text{types tested})$ bits. The
earlier context admission had chosen the best of 23 letters on the improving occurrences only and
admitted about 1,000 pieces per text at 2–3% precision; this test separates true one-letter tokens
from true splits with AUC 0.87–0.99. Declared before the eight-model run (`9aee7e0`), the new
decoder A accepted 3 of 5 true languages against 2 for the frozen decoder B, fixed the Occitan
failure (transfer CER 15.2% → 9.1%, excess 0.525 → 0.259), accepted nothing wrong or omitted, and
on the 12 released rejection-screen inputs accepted all 3 positives and none of 9 negatives. The
copy-mutate negatives reached the frozen 20,000,000-proposal limit in all 24 fits under both arms,
so that class was retired from later designs as inconclusive by construction.
[Report](../experiments/key-recovery-development/REPORT.md).

### First fresh confirmation: fails on sensitivity, 13 of 24

Forty-six works were pinned for eight languages (125 raw files, sha256 in
[sources.json](../experiments/key-recovery-confirmation/sources.json)); passages are the first
5,200 letters after removing every 80-word chunk that shares an 8-word shingle with earlier text.
Twenty-four blocks, three per language, each with a positive, a token shuffle and a frequency
copy: 576 fits, 48.3 fit-worker hours, frozen at `443098f`.

| Endpoint | Target | Result |
|---|---|---|
| wrong language / omitted language / negatives accepted | 0 / 0 / 0 | 0 / 0 / 0 of 48 |
| true languages accepted by A | ≥ 16 of 24 | **13** |
| A against B | A > B | 13 vs 8 |

A lowered transfer CER in all 24 blocks. Italian, English and Occitan 3/3; Czech and Old French
2/3; Latin, Catalan and German 0/3. The post-run diagnostic scored each true plaintext under every
prior: 10 of the 11 failures would have failed with a perfect key, because the true text itself
scored 0.52–1.40 bits over calibration under its own prior. Latin narrative prose against an
Aquinas-and-charters calibration, German psalms and charters against prose, and Catalan text that
the Occitan prior fits better than the Catalan one. The priors, not the key, were the bottleneck.
[Report](../experiments/key-recovery-confirmation/REPORT.md).

### Broadened priors and the second fresh confirmation: passes at the threshold, 16 of 24

Latin, German and Catalan priors were rebuilt from many works each (400,000 training letters,
calibration from two held-out works; 345 raw files pinned; roles assigned by the sha256 order of
author groups, never by score: [sources](../experiments/key-recovery-confirmation-v2/sources.json)).
The same released round-one texts then scored −0.21 to +0.36 under the new priors, and re-fitting
the 72 released inputs gave 19 of 24 with no false acceptance
([development](../experiments/key-recovery-v2-development/REPORT.md)).

The second confirmation (frozen `7d56dd1`; 46 new works; 576 fits; 43.9 worker-hours) passed:
**16 of 24** true languages accepted, 0 false acceptances in 72 wrong-language, omitted-language
and negative decisions, all blocks complete. English, Italian, German and Czech 3/3; Catalan 2;
Latin 1; Old French 1; Occitan 0 (its three new sources are OCR or diplomatic editions). B: 8/24.
Seven of the eight failures were now recovery failures: the true text would pass, but decoding
added a median 0.34 bits per letter. [Report](../experiments/key-recovery-confirmation-v2/REPORT.md).
This state is tagged `checkpoint/2026-09-28-v2-pass`, with an artifacts backup outside the repo.

### Where the decoding cost comes from, and four changes that did not remove it

On the 24 released positives, one true ingredient at a time
([oracles](../experiments/recovery-oracles/REPORT.md)):

| Supplied | Median transfer cost |
|---|---:|
| nothing (decoder A) | 0.344 |
| missing whole-token pieces | 0.259 |
| missing half pieces only | 0.459 |
| every missing piece | 0.190 |
| the true segmentation | 0.189 |
| true letters on A's own segmentation | 0.295 |
| the true key | 0.089 |

The lexicon carries most of the reducible cost; letters are secondary; half pieces help only
together with whole pieces. Four changes were then tried on the same released cases
([attempts](../experiments/lexicon-admission-development/REPORT.md)):

1. **Decoder C**, joint whole and half admission fed back through joint EM: 0.311, no change in
   the number of cases over the ceiling; in a full eight-prior run 19 true languages against A's
   20 at honest scoring, and 28 negatives capped. Not adopted.
2. **EM on the unpruned lexicon**, warm or cold: 0.347 and 0.412. Worse.
3. **Split-point moves** by key-search description length: 0.335, some moves in the wrong direction.
4. **Successor variety** (Harris): the decoder's split has the higher variety in 2,390 of 2,871
   wrongly split tokens, the true split in 343.

The residual error is systematic: a glyph run that begins the true second piece is attached to the
first (`l`+`chdy` read as `lch`+`dy`, about 1,200 tokens across the 24 fit passages). The key
compensates on the fitted passage, so the error shows only on transfer. Every cipher-internal
signal tried prefers the wrong split; at 5,200 letters the split point may not be recoverable
from the ciphertext alone.

### A scoring bug, found by an independent code review

`voynich/rejection.py` scores each run between unreadable tokens with its own `CharacterPrior.bits`
call, and each call adds an Elias-gamma length code. A transfer passage has a median 59 such runs,
so it paid about 0.13 bits per letter that the calibration score did not. The review also checked
the forward–backward recursion against brute force, the incremental refiner against the full
scorer, the context windows and the drivers; all correct. The fix (`voynich/rejection_v3.py`, one
length code per passage, context still reset at gaps) leaves every frozen file untouched. Rescored
post hoc, the second confirmation goes 16 → 20, but round-one Catalan block 2 is then accepted as
Occitan at 0.469 when Catalan is omitted: the bug had acted as a hidden safety margin. A 0.45
ceiling keeps every released round clean (17 on the second confirmation); treating Catalan and
Occitan as one decision group (`group_scores`) gives 15, 21 and 21 of 24 on the three released
rounds with no false acceptance. Both are candidates, not confirmed rules.
[Rescore](../experiments/transfer-length-rescore/REPORT.md).

### Voynich-like pairing (RESPACING 9)

The 48 released passages were encrypted again at the only Naibbe setting that matches the
manuscript's near-duplicate rate (about 75% of letters in pairs). The confirmed rule accepts 13 of
24; the candidate rule (one length code, Catalan–Occitan grouped, ceiling 0.50) accepts 19 with no
false acceptance; five negatives hit the work limit, so the declared "no cap" condition failed and
nothing was frozen. [Report](../experiments/respacing9-development/REPORT.md).

### The language screen on the manuscript, once

Pre-registered (`0cf1c3b`), then run on four blocks of ZL Eva text from the train and validation
folios: herbal A, stars B, balneological B and a mixed Currier-B block, each with a fit passage,
a transfer passage from later folios, a token shuffle and a frequency copy. Tokens with glyphs the
Naibbe encoder cannot emit (2.7%, mostly `?`) were dropped. The 30 reserved pages were not read.

| Block | Manuscript | Negatives | Capped fits | Coverage |
|---|---|---|---|---|
| herbal A | inconclusive | inconclusive | 24 / 24 | 0.882–0.886 |
| stars B | inconclusive | inconclusive | 24 / 24 | 0.905–0.909 |
| balneological B | unreadable | unreadable | 0 / 24 | 0.915–0.918 |
| mixed B | inconclusive | inconclusive | 24 / 24 | 0.855–0.864 |

Nothing was accepted. The keys need 652–815 units against a median 356 on Naibbe controls, so
pair-swap refinement hit the frozen work limit in all 72 fits of the 3,400-token blocks; coverage
was below every control (lowest control 0.961). Descriptively, the best-fitting prior is Occitan
for 11 of 12 inputs, including the shuffles; the manuscript's transfer excess (1.46–1.81) sits in
the negative band. Post hoc: each manuscript passage scores within 0.12 (fit) and 0.10 (transfer)
bits per letter of its own shuffle and frequency copy, whereas a real cipher passage beats its
shuffle under the true prior by a median 1.18 and 2.17. Under a Naibbe-class cipher of these eight
languages, token order on these pages carries no structure the screen can use. This says nothing
about other mechanisms, other languages, heavier pairing, or meaning.
[Protocol](../experiments/voynich-language-screen/PROTOCOL.md),
[report](../experiments/voynich-language-screen/REPORT.md).

### What this week changed in the rules

- Copy-mutate negatives are retired: they cannot conclude under the frozen work limit.
- Two outcome classes were added for manuscript text, **unreadable** (coverage below 0.95) and
  **inconclusive** (cap), so a mechanical failure is never counted as a linguistic rejection.
- Ninety-two works are now released for hidden evaluation (see each round's
  `released-source-ids.json`). Licensed medieval sources are finite; a third fresh confirmation
  needs a method that has clearly earned it on released data first.

---

## 9. What it all means

1. **No Voynich meaning has been recovered, and none is claimed.**
2. **The decoding method works under known conditions.** For a Naibbe-class cipher of Italian, about
   98% of letters and 73% of words come back from 20,800 letters of ciphertext alone. With perfect
   letters, word error on historical text is still 17–20%. The language screen, confirmed twice on
   fresh sources, names the true language of a 5,200-letter Naibbe passage 16 times in 24 at the
   published setting and 13 in 24 at the Voynich-like setting, with no false acceptance in about
   250 control decisions.
3. **Naibbe as a Voynich mechanism is constrained, not confirmed.** It needs about 75% letter pairing to
   match the near-duplicate rate, it still undershoots the v101 figure and the share of one-off forms,
   and it is the regime where the decoder is weakest. On the non-reserved pages the confirmed screen
   cannot conclude: the text needs twice the key units of real Naibbe ciphertext, reads at 86–92%
   coverage, and is indistinguishable from its own shuffle under every prior.
4. **The language is open, and no ranking should be read as a candidate.** Occitan fits the
   manuscript best under this cipher family, and fits the shuffled manuscript best too. Any run must
   rank candidate languages with the control's score and be willing to answer "none of these";
   here the answer is "cannot say".
5. **What would move this.** A higher work limit and a coverage-tolerant rule, each re-confirmed on
   controls, would let the screen conclude on manuscript text; longer passages would lower the
   decoding cost that still fails Latin and Old French; and a different mechanism or unmodelled
   language is untested. None of these is planned.

---

## 10. What remains open

| Item | Why | Cost |
|---|---|---|
| Fresh rejection confirmation | done twice: 13/24 with narrow priors, then 16/24 with rebuilt Latin, German and Catalan priors, 0 false acceptances ([round two](../experiments/key-recovery-confirmation-v2/REPORT.md)) | closed |
| Admit missing true pieces without false ones | whole-token admission adopted and confirmed; half pieces and split-point moves gave no gain; the residual split-point error may not be determined by 5,200 letters ([attempts](../experiments/lexicon-admission-development/REPORT.md)) | closed for now |
| Develop and test at RESPACING 9 | confirmed rule 13/24, candidate rule 19/24 with no false acceptance, five negatives at the work limit ([report](../experiments/respacing9-development/REPORT.md)) | a higher work limit, re-confirmed, before any freeze |
| Transfer scoring bug | one length code per gap inflated transfer excess by about 0.13 bits per letter; fixed in `voynich/rejection_v3.py`, frozen files untouched, not yet confirmed on fresh text ([rescore](../experiments/transfer-length-rescore/REPORT.md)) | part of any next freeze |
| Historical spelling model, retry | v4 missed by 0.05 points; needs a new author and its own protocol | minutes |
| Human review of the 50 suspect loci and the image pilot | needs a human eye | reviewer time |
| Language screen on non-reserved pages | run once, 2026-09-30: no decision; three blocks over the work limit, one unreadable; the manuscript scores like its own shuffle ([report](../experiments/voynich-language-screen/REPORT.md)) | a second run needs a higher work limit and a coverage-tolerant rule, both re-confirmed first; not planned |
| Which process fits the text | [mechanism tournament](../experiments/mechanism-tournament-v2/REPORT.md), 2026-12-02: natural language, Naibbe and grille far from every non-reserved block; copy-and-alter nearest, passes only herbal A at the limit; B blocks fit nothing; page vocabulary and line-edge effects are the gaps | done in [round three](../experiments/mechanism-tournament-v3/REPORT.md): two of three blocks called copying, stars B misses narrowly; post hoc fit; a blind test would need the reserved pages |
| Do labels follow drawings across pages | [label cribs](../experiments/label-cribs-v2/REPORT.md), 2026-12-02: 0 of 11 single-label plant pairs hit, exact or one letter off; strong link unlikely, weak link not excluded | matches in hand are used up |
| Line-edge words | [line edges](../experiments/line-edges/REPORT.md), 2026-12-03, exploratory: edge position picks forms by first and last letters; line-final -am is a line-end variant open to most a-words, not inflection | closed |
| Reserved pages | [blind test](../experiments/mechanism-tournament-v4/REPORT.md), 2026-12-02, by decision with the recovery gate unmet: six stars B pages spent (called copying); herbal A and balneological B blocks too short to pass the control, line lengths read only; 11 pages unread | none blind for stars B |

---

## 11. Reproducing

Commands for each experiment are in [REPRODUCE.md](REPRODUCE.md), and the code layout is in
[REPO_MAP.md](REPO_MAP.md). Recovery rounds keep a `PROTOCOL.md`, a `freeze.json` with hashes, and a
`results.json` or `summary.json`. Sealed rounds also keep evaluated records. Development runs are CPU
only. A 20,800-letter decode takes about 70–80 minutes per case. Downloaded sources are pinned by commit
and SHA-256 in each experiment's `sources.json`.
