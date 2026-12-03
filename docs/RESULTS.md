# Results at a glance

Every frozen or verified result, grouped by track. Numbers are as reported in the linked
record; "sealed" means the answers were hidden until predictions were saved. Nothing here
scores Voynich's reserved test pages.

Metrics: **BPC** bits per character (prediction; lower is better). **CER / WER** character
and word error rate (recovery; lower is better). See the [glossary](GLOSSARY.md).

## Prediction on Voynich text (validation pages; track closed)

| Experiment | Result | Reading | Record |
|---|---|---|---|
| Baselines | frequency 4.245 BPC; best copy baseline 2.699 | Local repetition explains a lot of predictability | [RESULTS.md](../experiments/RESULTS.md) |
| Qwen 1.7B adapters, 5 seeds | 2.483 BPC (SD 0.002) | Stable gain over copying | [REPLICATIONS.md](../experiments/REPLICATIONS.md) |
| Outer vs random layers | 2.4819 vs 2.4828 | No layer-specific effect | [LEARNING_CURVES.md](../experiments/LEARNING_CURVES.md) |
| Qwen 8B vs 1.7B (cloud) | 2.469 vs 2.477; interval crosses zero | Scale did not help measurably | [CLOUD_RESULTS.md](../experiments/CLOUD_RESULTS.md) |
| Character GRU from scratch, 3 seeds | 2.332 BPC | Beats the pretrained model | [CHARACTERS.md](../experiments/CHARACTERS.md) |
| Controls (shuffled, Timm, Naibbe) | gains of the same size on all | Prediction is not a meaning detector | [report](../experiments/report-completed/REPORT.md) |
| Context ablation, fixed GRU | 64 chars give 91% of the 8→128 gain; shuffled text gains too | History helps regardless of order | [CONTEXT.md](../experiments/CONTEXT.md) |
| Matched-context retraining, 18 runs | intact gain 0.123 vs shuffled 0.137 BPC | No extra benefit for intact text | [report](../experiments/report-matched/REPORT.md) |

## Corpus statistics (training pages)

| Experiment | Result | Reading | Record |
|---|---|---|---|
| Word-length adjacency, 11 languages | Voynich +0.218 (v101), +0.169 (EVA); languages −0.18 to +0.07; controls ≈ 0 | Rules out spaced substitution of a Romance language; does not identify the text | [report](../experiments/language-comparison/REPORT.md) |

## Text–image association (parked)

| Experiment | Result | Reading | Record |
|---|---|---|---|
| Root-colour pilot, 59 labels | +1.45 points over controls, p = 0.35 | No association established | [report](../experiments/association/REPORT.md) |
| Complex features, 123 descriptions, 12 tests | no corrected signal | Same | [report](../experiments/association-complex/REPORT.md) |
| Broad domains, 63 folio groups | text 72% balanced accuracy; hand/layout 94%; no gain from adding text | Domain and production are entangled | [report](../experiments/image-domains/REPORT.md) |
| Folio scans and pixel descriptions | 213 scans, 228 panels archived | Data only; no inference | [data/folios](../data/folios/README.md) |
| Object–Relation pilot | 24 panels; 2 with figures in linked basins, 5 with vessels beside botanical groups | Single AI development annotations; independent agreement pending | [pilot](../data/folios/object-pilot/REPORT.md) |

## Cipher recovery on sealed Italian passages (active)

Positive controls first, then the codebook-free Naibbe rounds. "Letters" is passage length.

| Round | Setup | Result | Record |
|---|---|---|---|
| **Language screen, second fresh confirmation (sealed)** | 24 blocks (3 per language), 46 new works, rebuilt Latin/German/Catalan priors; positive + shuffle + frequency copy × 8 priors = 576 fits | **16/24 true languages accepted** (target 16), 0 wrong, 0 omitted-language, 0/48 negatives; en/it/de/cs 3/3, ca 2, la 1, fr 1, oc 0; B 8/24; 43.9 worker h; median decoding cost 0.34 bits/letter | [report](../experiments/key-recovery-confirmation-v2/REPORT.md) |
| Language screen, first fresh confirmation (sealed) | 24 blocks, 46 new works, original priors; 576 fits | fails: 13/24 (target 16), 0 false; CER fell 24/24; 10 of 11 failures are prior mismatch (true text 0.52–1.40 over calibration) | [report](../experiments/key-recovery-confirmation/REPORT.md) |
| Whole-token admission (dev, released cases) | leave-one-out context admission of rare one-letter tokens; 5 released cases + 12 released rejection inputs × 8 priors | 3/5 accepted vs 2/5; Occitan CER 15.2% → 9.1%; 0/9 negatives accepted; copy-mutate capped 24/24 (class retired) | [report](../experiments/key-recovery-development/REPORT.md) |
| Broadened priors (dev, released round one) | latin_broad2 / german_broad2 / catalan_broad2, 400,000 letters each; 216 new fits | 19/24, 0 false (round one A: 13) | [report](../experiments/key-recovery-v2-development/REPORT.md) |
| Decoding-cost oracles (dev) | 24 released positives, true model, one true ingredient at a time | median transfer cost: A 0.344; + whole pieces 0.259; + all missing pieces 0.190; true segmentation 0.189; true letters 0.295; true key 0.089 | [report](../experiments/recovery-oracles/REPORT.md) |
| Decoder C / variant D / split shift (dev) | joint whole+half admission through EM; EM on unpruned lexicon; MDL split-point moves | 0.311 / 0.347–0.412 / 0.335 vs 0.344; ceiling failures unchanged; full C run 19 vs A 20, 28 capped negatives; not adopted | [report](../experiments/lexicon-admission-development/REPORT.md) |
| Transfer length-code bug (post-hoc rescoring) | one Elias code per run → one per passage (`rejection_v3`) on all released rounds | +0.13 bits/letter median inflation; honest scoring: v2 16 → 20 but round-one Catalan block 2 accepted as Occitan when omitted (0.469); ceiling 0.45 clean everywhere (v2 17); Catalan–Occitan group 15/21/21, 0 false | [report](../experiments/transfer-length-rescore/REPORT.md) |
| RESPACING 9 (dev, released passages re-encrypted) | 24 blocks at 75% pairing, new keys; 576 fits | confirmed rule 13/24; candidate rule 19/24, 0 false; 5 negatives capped → not frozen | [report](../experiments/respacing9-development/REPORT.md) |
| Old Czech / Old Occitan extension | 2 fresh source/key pairs; 8 active languages, 400,000 letters each; 16 fits | correct fit/transfer rankings 2/2, acceptance 1/2 (Czech); omissions rejected 2/2; transfer CER Czech 5.54%, Occitan 15.19%; no caps, 0.966 worker h; feasibility target failed | [report](../experiments/language-expansion/REPORT.md) |
| Historical language coverage | 3 fresh historical source/key pairs; 8 models, 400,000 letters each; 24 fits | expanded true-language rankings 3/3 on both passages, acceptance 1/3 (Latin); omissions rejected 3/3; German transfer CER 45.69% → 12.48%, Latin 12.37% → 6.69%, Catalan 9.27%; no caps, 1.386 worker h; feasibility target failed | [report](../experiments/language-coverage/REPORT.md) |
| Rejection development follow-ups | 3 released source/key blocks; 3 new frequency-preserving copying pairs × 5 priors | candidate positives 3/3 vs original 2/3; stronger copies rejected 3/3 at 98.47–98.64% coverage, no caps; 15 fits / 1.028 worker h; development only | [report](../experiments/rejection-followups/REPORT.md) |
| Bounded incremental refiner benchmark | 4 fixtures × 3 backends × 2 warmed runs; old objective retained | copying-fixture swap batch 4.817 → 0.155 s (31.1×); RSS 1,694 → 331 MiB; every winning pair and exact score match; not an end-to-end speedup | [benchmark](../experiments/rejection-followups/benchmark.json) |
| Rejection + fixed-key transfer (resource repair) | 3 of 10 planned source/key blocks, 45 fits; old five-language decoder | positives accepted 2/3; shuffle rejected 3/3; absent language rejected 3/3; copy rejected 2/3 plus 1 inconclusive; 8.884 fit-worker h; stopped on refinement caps | [report](../experiments/rejection-transfer-v2/REPORT.md) |
| Rejection + fixed-key transfer (first attempt) | first English positive, 5 fits | English wins both rankings; wrong-language refinement caps make positive and absent-language decisions inconclusive | [report](../experiments/rejection-transfer/REPORT.md) |
| Assisted | substitution with spaces; Naibbe with codebook | 100% letters and words; 99.4% letters | [report](../experiments/decipherment/REPORT.md) |
| Segmentation | frozen lexicon segmenter on exact letters, 24 fresh passages | WER 6.1% modern, 39.9% historical | [report](../experiments/segmentation/REPORT.md) |
| Verse word model | exact letters, 4 fresh Villani + 4 VIT passages; paired baseline | Villani WER 28.37% → 27.35%; VIT 8.49% → 8.38%; misses 3-point transfer threshold; historical rubrics retained in error (2.24% of words) | [report and caveat](../experiments/word-segmentation-v2/REPORT.md) |
| Context admission of rare pieces (dev) | 20,800 letters, RESPACING 17 and 9 | CER 1.79% → 6.24% and 3.30% → 9.99%; 832–1,597 admitted, 2–3% true: rejected | [report](../experiments/length-scaling-v5/REPORT.md) |
| Post-reparse pruning (dev) | 20,800 letters, 3 dev texts | CER 1.79% → 1.63% (not adopted); spurious pieces 178–200 → 3–6, missing unchanged 33–38 | [report](../experiments/length-scaling-v4/REPORT.md) |
| Decoder at RESPACING 9 (dev) | same texts, 75% of letters paired | mean CER 3.30% (vs 1.79% at 17); missing pieces 52–56 | same |
| Word segmentation v4 (historical spelling) | dev, then fresh Sacchetti (4 passages); modern half invalid | dev prose 8.65% → 6.80%, verse 20.68% → 14.95%; Sacchetti 8.82% → 6.87% (−1.95, threshold 2): not promoted | [report](../experiments/word-segmentation-v4-fresh/REPORT.md) |
| Naibbe near-duplicate grid | 90 encryptor settings × 2 seeds | reaches EVA 8.33% only at RESPACING 9 (best 9.36%); never v101 12.2%; hapax types 55–62% vs Voynich 71% | [report](../experiments/naibbe-near-duplicates/REPORT.md) |
| **Round six (sealed)** | ciphertext-only cases × ~20,900 letters; **valid: 4 historical (2 Dante, 2 Compagni)**; 2 ParTUT cases invalid (ISDT-train leakage) | historical CER 3.85% → **1.83%**, WER 34.1% → **26.8%**; 4/4 improve; gate 0/4 | [report](../experiments/joint-recovery-v6/REPORT.md) |
| Context reparse + key refit (dev) | square-root baseline plus two reparse/refit rounds; 10,400 / 20,800 letters | mean CER 2.45% / **1.79%** (baseline 3.19% / 3.25%); modern 20,800 1.31% CER, 12.8% WER; glue-test candidate collapses | [report](../experiments/length-scaling-v3/REPORT.md) |
| Length-aware lexicon (dev) | thresholds scaled linearly (primary) or by √length; 10,400 / 20,800 letters | linear 4.78% / 5.14% (fails); √ 3.19% / 3.25% vs unscaled 3.39% / 4.18% | [report](../experiments/length-scaling-v2/REPORT.md) |
| Length scaling (dev) | round four on 5,200 / 10,400 / 20,800-letter prefixes of 3 dev texts | mean CER 5.62% → 3.39% → 4.18%; spurious pieces 32–75 → 295–408 at 20,800; rule not met | [report](../experiments/length-scaling/REPORT.md) |
| Voynich transcription suspects | training pages, v101 and EVA, 25k-token natural controls | near-hapax 10.4% / 6.8% of tokens vs 0.9–2.6% natural; 447/2,878 lines differ by ≥ 2 words | [report](../experiments/voynich-suspects/REPORT.md) |
| Language-ID control | 5 Naibbe ciphertexts (Latin, Old French, German, English, Italian) × 5 equal priors | true language ranks first 5/5; median margin 1.28 bits/letter; Italian smallest (0.75) | [report](../experiments/language-id/REPORT.md) |
| Round five (v3 segmenter in Naibbe) | ciphertext only, 8 sealed cases (4 Dante, 4 Compagni), paired arms | CER 5.63% unchanged; WER 45.81% → 41.46% segmentation only (8/8 improve), 41.69% with v3 polish; gate failed | [report](../experiments/joint-recovery-v5/REPORT.md) |
| v3 unknown-word model | exact letters, 4 fresh Compagni + 4 ParTUT passages; paired baseline | Compagni WER 24.01% → 17.46%; ParTUT 7.23% → 6.05%; transfer threshold passed; 10% word gate not met | [report](../experiments/word-segmentation-v3-fresh/REPORT.md) |
| Codebook-free v0 | annealing, mean score, 1,200–1,800 letters | modern substitution ok; historical selection fails; Naibbe 300%+ CER | [report](../experiments/codebook-free/REPORT.md) |
| Standard methods | MDL selection, Nuhn beam, BK&K HMM, prose prior | 7/8 substitution and homophonic controls exact; Naibbe still 300%+ | [report](../experiments/standard-decipherment/REPORT.md) |
| Joint EM, round one | latent parses, role emissions, 5,200 letters | CER 12.5% modern, 33.5% Dante; WER 58% / 87% | [report](../experiments/joint-recovery/REPORT.md) |
| Joint EM, round two | + usage pruning, + Petrarch verse in prior | **CER 9.5% modern, 10.3% Dante**; WER 54% / 60% | [report](../experiments/joint-recovery-v2/REPORT.md) |
| Joint EM, round three | + lexical polish after the round-two decoder | CER 8.8% modern, 10.5% Dante; WER 54% / 56%; polish gains 0.5–1.5 points paired | [report](../experiments/joint-recovery-v3/REPORT.md) |
| Joint EM, round four | + lexicon repair before refinement; four Dante passages (modern test text exhausted) | **CER 5.7% Dante**; WER 45%; parse agreement 90% → 93% on every case | [report](../experiments/joint-recovery-v4/REPORT.md) |

Development findings that shaped the rounds (development text only):

| Finding | Evidence | Record |
|---|---|---|
| Search, not scoring, blocked recovery | true key scores best under every objective; only EM reaches it | [round one dev](../experiments/joint-development/REPORT.md) |
| Length is a hard limit | 77% CER at 1,300 letters, 4.6% at 2,600, 3.2% at 5,200 with true splits | same |
| Splits and letters must be learned jointly | fixed splits with 14% errors collapse EM to 77% | same |
| Pruning helps, one pass suffices | 14.2% → 10.4% prose, 12.2% → 9.4% modern | [round two dev](../experiments/joint-development-v2/REPORT.md) |
| Verse prior fixes verse | Petrarch dev 53% → 9.5%; no regression on prose | same |
| Remaining error is in mis-parsed tokens | 0.5–1.0% letter error inside correct parses; ~12% of letters in wrong parses; confirmed on fresh text (0.5–1.4%, 10–14%) | [round three dev](../experiments/joint-development-v3/REPORT.md), [fresh](../experiments/joint-recovery-v3/REPORT.md) |
| Polish weight 1 is the only safe setting | higher weights help prose, hurt verse; token re-parsing and warm EM restarts rejected | [round three dev](../experiments/joint-development-v3/REPORT.md) |
| The lexicon, not the model, limits parsing | with the true piece lexicon the same EM reaches 97% agreement and 0.5% CER | [round four dev](../experiments/joint-development-v4/REPORT.md) |
| Two lexicon defects, both repairable from ciphertext | spurious whole pieces are all bigram concatenations (count ≈ expected from the halves); missing pieces are rare-letter pieces below the threshold; repair 10.9% → 5.0%, 9.3% → 5.5%, 9.5% → 6.2% | same |
| Lower thresholds and global admission fail | candidate threshold 3: 12.0%; complements for every token: 17.2% | same |
| Perfect letters do not fix historical word boundaries | development WER 15.3% historical prose, 6.9% modern, 28.5% Petrarca | [segmentation audit](../experiments/segmentation-audit/REPORT.md) |
| Fixed-key context reparse rejected | paired mean CER 4.97% → 4.67%, below the predeclared 1-point improvement; WER 37.3% → 36.0%; no fresh evaluation | same |
| Extra spaces are missing word forms | 83–90% of extra spaces fall inside lexicon-missing words; adding them (oracle) gives historical WER 2.29% | [diagnosis](../experiments/word-segmentation-v3/REPORT.md) |
| Letter-level unknown-word cost fixes much of it | development WER 15.27% → 8.65% prose, 28.49% → 20.68% verse, 6.89% → 5.61% modern | same |
| Training-only verse words help held-out Petrarca | WER 28.49% → 14.04%, historical prose 15.27% → 14.92%, modern unchanged at 6.89%; weight 1 selected before fresh sources fetched | [word model](../experiments/word-segmentation-v2/REPORT.md) |

## Linear A (stopped, 2026-09-24)

The [closeout](LINEAR_A_CLOSEOUT.md) covers all follow-ups; [LINEAR_A.md](LINEAR_A.md) preserves
the chronology. Work stopped at the user's request. No further search or experiment is queued.

Each method had to find Greek in Linear B (DĀMOS Knossos) at Linear A's size before Linear A was
run. Rounds one to three failed that control. Rounds four and five found no lead that survived
their controls. The 2026-09-24 audit below supersedes the original threshold and profile
interpretations. No supported Linear A language identification exists.

| Round | Method | Result (Linear B control: Greek identified) | Record |
|---|---|---|---|
| Anchors | Linear B Cretan toponyms in Linear A; `ku-ro` totals | 2 of 14 found, chance 0.025; 8 of 37 totals exact | [report](../experiments/linear-a/REPORT.md) |
| One | lexicon match, Linear B spelling, 8 languages | 10% of draws; gate 90%; failed | [report](../experiments/linear-a/REPORT.md) |
| Two | lexicon match plus name–position agreement | 0% of 20; failed | [report](../experiments/linear-a-context/REPORT.md) |
| Shared words (exploratory) | Linear A types also in Linear B | 94 against 72.7 by chance (max 88); no gate | [report](../experiments/linear-a-context/REPORT.md) |
| Three | entry words against 4 proper-name lists | 0% of 20; failed | [report](../experiments/linear-a-names/REPORT.md) |
| Four | 7 probes: Egyptian place names, Keftiu names, gods, trade words, profiles, spelling rules, role transfer | no probe below p = 0.007; `-re`/`-ru` → `-ro` 12 pairs vs 3.1 (p = 0.0099, the floor of 100 null runs); Levant name-profile lead gone after length matching | [report](../experiments/linear-a-probes/REPORT.md) |
| Five | length-matched profiles vs TLHdig Hittite, Luwian, Palaic, Hurrian, Hattic, Akkadian | gate passed (Linear B → Greek 20 of 20; Linear A → Hittite 20 of 20) but shuffled syllables give Hittite 20 of 20 too; artefact of *o*/*u* and syllable frequencies | [report](../experiments/linear-a-tlhdig/REPORT.md) |
| Profile repair | unique types, common exact lengths, explicit shuffle control | Luwian self-control 19/20, Palaic 20/20 (164 types); real and shuffled Linear B both Greek 20/20, so gate fails | [audit](../experiments/linear-a-audit/REPORT.md) |
| Correspondence repair | 9,999 null draws; same split and threshold | held-out discovered rule p = 0.1653; pre-named 12 pairs vs 2.9244, p = 0.0001, exploratory only | [audit](../experiments/linear-a-audit/REPORT.md) |
| Trade-control repair | 999 null draws instead of an unreachable 50-draw test | 3/20 samples pass versus 18 required; gate failed | [audit](../experiments/linear-a-audit/REPORT.md) |
| Structural test | final sign / sign-pair features predict numeric-entry position on unseen types | 4/20 size-matched Linear B samples pass; required 18; shuffled 0/20; Linear A not scored | [report](../experiments/linear-a-structure-v2/REPORT.md) |
| Correspondence source audit | all 12 pairs checked; literal signs, intact readings; preserve stems and ending counts | 6 pairs survive; length null p = .0011, length + final onset p = .1605; required both, specific adaptation lead archived | [report](../experiments/linear-a-correspondence/REPORT.md) |
| Accounting-program feasibility | opaque word-triggered integer sums/balances, whole-object folds | not evaluable: 7 eligible KN objects vs 33 A; no natural-data fits or permutations; 30-object synthetic recovery is only a software test | [report](../experiments/linear-a-ledger/REPORT.md) |
| Source-checked accounting development | nine annotated accounts, exact units, published functions | eight objects; two strict balances, six uncertain/incomplete, one dimension negative; no A scoring | [report](../experiments/linear-a-account-benchmark/REPORT.md) |
| Parentage feasibility | five B fixtures; literal markers and ordered A shapes | 48 graphic rows on 22 A objects; two pair-shaped hits contain non-name signs; no semantic inference | [report](../experiments/linear-a-kinship/REPORT.md) |
| Person-slot source audit | HT85/117 images, edition and contextual comparisons | 43 rows on 2 objects; 32 counted words, 3 counted logograms; provisional te-ja-re reading; no parentage formula | [report](../experiments/linear-a-person-slots/REPORT.md) |
| Qi-tu-ne role contrast | HT7 image collation against HT87/117 headings | 3 reviewed occurrences on 3 objects: 1 count-associated, 2 headings; person/category distinction unresolved | [report](../experiments/linear-a-qi-tu-ne/REPORT.md) |
| Name/designation control | 38 source-labelled Linear B cases on 19 objects; whole-object holdout | layout recall 37.4%, coverage 39.4%; feature ceiling 84.9%; 0/177 evaluable negatives pass; gate failed, no A scoring | [report](../experiments/linear-b-person-role/REPORT.md) |
| Relational family-reference control | 19 expressions on 16 B objects; 7 unresolved source cases | form-only family recall 50%; primary exact frames 0/19 calls; 3 intact i-*65 expressions added; no predicted edges or A scoring | [report](../experiments/linear-b-relations/REPORT.md) |
| Theban sign-function audit | 13 source objects; six published conversions; two account rivals | three conversion discrepancies; neither account eligible; surface adjudication pending; no semantic prediction | [report](../experiments/linear-b-theban-65/REPORT.md) |
| Theban image-access audit | Four target objects; catalogue and scholarly image routes | full-context images not obtained; Gp124 glyph crop insufficient; lead parked pending scans | [report](../experiments/linear-b-theban-images/REPORT.md) |

## Proto-Elamite (number systems, validated on proto-cuneiform)

| Round | Method | Control (proto-cuneiform) | Proto-Elamite | Record |
|---|---|---|---|---|
| One | two-sign tablets solved for the N14/N01 ratio | 10 recovered (p = 0.001); 6 missed; gate failed | not run | [report](../experiments/proto-elamite/REPORT.md) |
| Two | joint search, 3 latent systems | sexagesimal and capacity values exact; gate passed | N14 = 10 (11 tablets) and 6 (9 tablets) recovered blind | [report](../experiments/proto-elamite-joint/REPORT.md) |
| Three | object signs by strict arithmetic label | 15 tablets labelled; gate failed | not run | [report](../experiments/proto-elamite-signs/REPORT.md) |
| Four | object signs by held-out system label | barley on capacity tablets, p = 0.018 | grain signs M288/M036/M297 on 10 of 11 capacity vs 1 of 8 counting tablets, p = 0.0012; people/animal signs p = 0.55 | [report](../experiments/proto-elamite-signs-loo/REPORT.md) |
| Five (exploratory) | constant quantity ratios between consecutive entries, 46 pairs | no control available | only survivor is a ratio of 1 (repeated amounts); no exchange rate found | [report](../experiments/proto-elamite-ratios/REPORT.md) |

## Etruscan (branch `etruscan`; closed 2026-09-24)

The [closure report](ETRUSCAN.md) consolidates the six modeling stages, source audit,
preservation checks and limits. These stages use different samples and metrics.

| Stage | Main result | Record |
|---|---|---|
| Formula context | 44.1% balanced accuracy; internal gate passed, KIN/LIFE precision only 6% each | [report](../experiments/etruscan/REPORT.md) |
| Fresh-word test | 28.1% balanced accuracy on 49 nominally fresh words; failed; freshness later qualified by loader audit | [report](../experiments/etruscan-fresh/REPORT.md) |
| Repair and abstention | 85.4% accepted precision at 45.0% coverage; no accepted KIN/NUM/LIFE calls; failed | [report](../experiments/etruscan-repair/REPORT.md) |
| Names as scaffolding | Joint model 0/8 targets; local model 1/8; failed | [report](../experiments/etruscan-scaffolding/REPORT.md) |
| Complete participant graphs | 10/16 exact; 11/11 accepted relationships correct, 11/23 recovered; failed recall gate | [report](../experiments/etruscan-graphs/REPORT.md) |
| Clause coverage | 4/20 exact; 4/8 accepted relationships correct, 4/36 recovered; 0/8 mixed graphs; failed | [report](../experiments/etruscan-clauses/REPORT.md) |
| Evidence audit | 9 exposed cases: 3 corroborated, 1 partly corroborated, 3 disputed, 2 unverified; all await expert review | [report](../experiments/etruscan-evidence/REPORT.md) |

No unknown-word predictions or new meanings are validated. Earlier scores remain
unchanged; all 66 exposed monuments are development material.

## Operational

| Item | Status | Record |
|---|---|---|
| Cloud compute | pod and volumes deleted 2026-09-21; $8.89 balance at check | [audit](../experiments/cloud-cleanup.json) |
| Voynich final test pages | never scored | all reports |
| Reserved Voynich mechanism test | closed until a recovery gate is met | [protocol](../experiments/joint-development/PROTOCOL.md) |
| Language screen, non-reserved pages (2026-09-30) | no decision: 3 blocks inconclusive (work limit), 1 unreadable (coverage 0.917); 0 accepted; manuscript within 0.12 / 0.10 bits of its own shuffle on fit / transfer, where cipher passages separate by 1.18 / 2.17 | [report](../experiments/voynich-language-screen/REPORT.md) |
| Mechanism tournament, non-reserved pages (2026-12-02) | four generators (natural, Naibbe, self-citation, grille), ten key-free statistics; round one failed gate one (natural 83.5–90%), round two passed all gates; herbal A called self-citation at the limit (24.7 vs 25.9), stars B and balneological B called none; natural, Naibbe and grille 7–19× further; page vocabulary 0.12–0.14 bits is below the copying range and inside the natural range | [report](../experiments/mechanism-tournament-v2/REPORT.md) |
| Mechanism tournament round three (2026-12-02) | wider copying family (text-wide pool, line-edge marks), twelve features; all gates pass; herbal A copying (13.9 vs 38.4), balneological B copying (32.9 vs 40.6), stars B none (38.8 vs 37.2, length adjacency 0.202 vs ≤ 0.195); other mechanisms 13–36× further; generator built after seeing the values | [report](../experiments/mechanism-tournament-v3/REPORT.md) |
| Mechanism tournament blind test, reserved pages (2026-12-02) | round-three family unchanged, simulations redrawn in reserved shapes, gates per block; herbal A (653 tokens) and balneological B (973) fail gate one and are not scored; stars B (2,818) passes and is called copying (16.2 vs 35.4; others 11–24× further); shuffled stars B called grille, so the predicted "none" fails; six stars B reserved pages spent | [report](../experiments/mechanism-tournament-v4/REPORT.md) |
| Line-edge words, exploratory (2026-12-03) | words tied to line start or end, non-reserved pages; 6/7 (A) and 20/16 (B) words tied, one edge-only word per list; effect sits in first and last letters; one-letter-added pattern no more frequent at edges than mid-line | [report](../experiments/line-edges/REPORT.md) |
| Word frequency along the pages, exploratory (2026-12-03) | folio order, non-reserved pages; per-word variance split into language, section, hand, within-section line and counting noise; position line beats shuffled order for 1 of 34 words after correction (`chor`); 0 of 291 within-section rank trends at FDR 5%; first and last words listed, four of the first ten unique | [report](../experiments/page-order/REPORT.md) |
| Image words, exploratory (2026-12-03) | excess words per section, within Currier language, paragraph text, block permutation, FDR 5%; B: balneological 9, stars 5, herbal 13, cosmological 0, text-only 0; A: pharmaceutical 22, herbal 44; hand 2 balneological 10; within-language shuffles ≈ 0; pooled herbal 93 against 29 from language alone; section still tied to quire | [report](../experiments/image-words/REPORT.md) |
| Label cribs (2026-12-02) | label beside a small pharmaceutical plant against the matched herbal page; round one (Stolfi list) 0 hits, two of five assignments later found wrong; round two (voynich.nu matches, labels by Petersen fragment number) 0 exact and 0 near hits in 9 fresh pairs; all three valid same-plant pairs miss; no link found | [round one](../experiments/label-cribs/REPORT.md), [round two](../experiments/label-cribs-v2/REPORT.md) |
