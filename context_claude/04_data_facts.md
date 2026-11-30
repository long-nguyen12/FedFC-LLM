# Measured facts (2026-11-29, local data)

## TRUE (`datasets/TRUE_Dataset`)

- **Layout:**
  - `test/` 433 JSON and `train_val/` 2,492 JSON; the ids match `test_set.txt` and `train_val_set.txt` exactly;
  - `<split>_output/<id>/1..7.jpeg` frames: 3,023 / 17,353 files; at most 7 per claim, low resolution (e.g. 320×180, 198×360); 11 claims have no frames;
  - `<split>_video/<id>.mp4`: 433 / 2,492.
- **JSON fields:** `url`, `claim`, `rating`, `content`, `video_information` (`video_id`, `video_date`, `platform`, `video_headline`, `video_transcript`, `video_description`, `video_length`, `video_url`), `original_rationales`, `summary_rationales`, `evidences` (`num_of_evidence`, `evidenceN` = [text quoted in the Snopes article, links]), `relationship_with_evidence` (LLM explanations), `other`.
- **Ratings:**
  - test: True 124, False 156, Mixture 40, Miscaptioned 41, Correct Attribution 33, Mostly True 18, Mostly False 12, Fake 9;
  - train_val: True 674, False 915, Mixture 267, Miscaptioned 229, Correct Attribution 166, Mostly False 115, Mostly True 82, Fake 44;
  - total SUPPORT 1,097, REFUTE 1,828.
- **Splits (loader):**

  | Split | Claims | REFUTE | SUPPORT |
  |---|---:|---:|---:|
  | train | 2,243 | 1,413 | 830 |
  | dev | 249 | 157 | 92 |
  | test | 433 | 258 | 175 |

- **Platforms:** Twitter/X 1,068, YouTube 835, TikTok 514, Facebook 159, Instagram 100, NYT 70, Fox News 57, Reddit 47, NBC 37, CNBC 29, others < 10.
- **Transcripts (Deepgram):** empty for 979 claims (test 152); median 48 words, p90 about 400, max 1,930.
- **mp4:**
  - all readable; with audio 2,421 / 2,492 (train_val) and 424 / 433 (test);
  - duration median 47.7 / 45.0 s, p90 180.8 / 161.3 s, p99 284.1 / 271.0 s, max 922.4 / 299.6 s; over 300 s: 5 / 0;
  - total 50.2 h / 8.3 h, 35.9 GB / 5.3 GB.
- **Claim-text-only probe** (TF-IDF + logistic regression, class-balanced, train_val → test): macro-F1 0.640 (word 1–2 grams) / 0.636 (char 2–5).
- **Official split duplicates:** 22 claim texts occur in both test and train_val (20 test–train, 2 test–dev after the carve). All have the same label; only 6 have identical frames.
- **Evidence field:** median 1 piece, none in 649 claims. A rough regex finds verdict-like words in about 10% (noisy: it includes "true"). Never an input.

## Veritas (`datasets/veritas_export`)

- **Files:**
  - `claims.json` (223 MB, 27,000 claims), `media.json`;
  - `images/` 9,254 jpg, `videos/` 5,886 mp4 (30 GB);
  - `readme.txt` (schema, scoring); exported 2026-10-28 with filter "Released split: quarter=True"; 8 media are missing from the store and are not referenced.
- **Quarters:** 2020Q1–2026Q3, about 1,000 claims each. 2026Q2–Q3 (2,000 claims) have no verdict, no `is_rectified` and no validation flags: unlabeled.
- **Media per claim:** none 13,455; image 7,586; video 5,574; video+image 385.
- **Labeled video claims (5,144):**
  - original Compromised 3,125, original Intact 6, original NEI 3;
  - rectified (LLM-written) Intact 2,010.
  - Video claims without a verdict: 815 (2026Q2–Q3).
- **`variant_id`:** 23,577 values, each used once. No original–rectified pair can be linked inside the export, because the partner is not exported.
- **Videos per claim:**
  - 2,970 videos belong to one original claim, 1,805 to one rectified claim;
  - 79 videos are shared by claims with both labels, always in the same split;
  - 1 video is shared between train and test.
- **Splits (loader, NEI excluded):**

  | Split | Claims | REFUTE | SUPPORT |
  |---|---:|---:|---:|
  | train (≤ 2025Q3) | 4,344 | 2,685 | 1,659 |
  | dev (2025Q4) | 333 | 202 | 131 |
  | test (2026Q1) | 464 | 238 | 226 |

- **Language:** 27% of claim texts have < 90% ASCII characters (multilingual; the example is Spanish).
- **Top publishers** (first review): AFP 6,206; Vishvas News 1,420; dpa 1,249; Lead Stories 1,188; BOOM 1,155; Newschecker 1,092; Factly 1,083; The Quint 932; Full Fact 601. Snopes: 27 reviews.
- **Overlap with TRUE:** 0 review URLs.
- **mp4:** all 5,886 readable; 5,865 with audio; duration median 34.2 s, p90 131.6 s, p99 264.2 s, max 918 s; 1 over 300 s; 90.5 h of audio (mean 55.6 s); size median 2.7 MB, max 144 MB.
- **Claim-text-only probe** (video claims, train ≤ 2025Q3 → 2025Q4 + 2026Q1, 797 claims; is_rectified as label = Intact):
  - macro-F1 0.761 (word) / 0.777 (char);
  - top Intact features: "video", "the video", "2019", "2018", "2021", "shows";
  - top Compromised features: "recent", "2025", "israel", "covid".

## Claim-only bias model (I2, `scripts/bias_model.py`, 2026-11-30, splits after dedup)

| Client | Train claims | Out-of-fold macro-F1 (train) | Dev macro-F1 | Dev claims where the bias model is wrong |
|---|---:|---:|---:|---:|
| TRUE | 2,222 | 0.624 | 0.658 | 80 / 247 |
| Veritas | 4,343 | 0.819 | 0.819 | 57 / 333 |

- The model is TF-IDF char 2–5 plus class-balanced logistic regression, one per client.
- The Veritas dev score (2025Q4 only) is higher than the earlier probe's 0.777 (2025Q4 + 2026Q1, different protocol). The VLM must beat 0.819 on Veritas dev to show it uses more than claim style.
- The Veritas bias-conflicting dev subset is small (57), so its macro-F1 is noisy.
- TRUE train SUPPORT rate after dedup: 824 / 2,222. Logit-adjustment offset log(824/1,398) = −0.5286.

## Rationale fields as explanation targets (2026-11-30; scratch; all 8,066 labeled claims)

- **Outside-source regex:** Snopes, review, article, according to, reported, told, source, URL. It is a lower bound, because dates and names taken from the article are not counted.
- **TRUE:**
  - `summary_rationales.synthesized_rationale`: 100% present; median 133 tokens (p90 163, max 219); 93% state the rating ("rated as 'True'"); 33–34% have outside-source words.
  - `original_rationales.main_rationale`: 100% present; median 29 tokens (p90 52); 8–10% outside-source.
- **Veritas** (all explanations are English, written by 4 LLM raters reading the review):
  - `integrity.explanation`: **0%** present. The label we use has no explanation.
  - Video `media_verdicts[].authenticity.explanation`: about 100% for both labels; median 55 tokens; 28–33% outside-source. It uses "misrepresented / misleading / out of context" in 29.5% of Intact rectified train claims vs 28.7% of Compromised ones, so it contradicts the Intact label about a third of the time.
  - `context_coverage.explanation`: 38% of train; 99.6% of these are Intact.
  - `veracity.explanation`: 44% of train; present for 100% of Intact but only 8.9% of Compromised claims.
- **Consequence** (`reviews/explanation_plan.md`): raw rationales are not usable as direct targets. They cite outside evidence, and the Veritas fields leak the label or contradict it.

## Frame-policy measurements (2026-11-29; scratch; all 8,066 labeled claims and their 7,961 videos)

- **Method:** `av` metadata; token counts reproduce transformers 5.17 `smart_resize` + `sample_frames`; text counted with the Qwen2.5-VL-7B tokenizer (offline).
- **Token rule:** 1 visual token per 28×28 px after the 2×2 merge, 2 frames per temporal patch, +2 marker tokens per video. P2.2 prompt incl. the answer token: 37 tokens. A 448² budget makes 16:9 frames 336×588 (252 tokens per 2 frames); 336² makes them 252×448 (144).
- **Short side (median / p90):** TRUE 720 / 1,080; Veritas 480 / 874.
- **Duration of labeled-claim videos:** TRUE median 47.1 s, p99 282.9, max 922.3; Veritas median 36.0, p99 267.9, max 300.0 (the 918 s video belongs to an unlabeled claim).
- **Videos per Veritas claim:** 1 → 4,953; 2 → 187; 4 → 1. Unique videos: TRUE 2,925, Veritas 5,036 (train 4,500 / dev 343 / test 488 video slots).
- **Text tokens:** claim median 25 / 27 (TRUE / Veritas), max 123 / 274. TRUE transcript median 64, p99 965, max 2,575; 3.09 tokens per second of video. Veritas transcript ESTIMATE from that rate: median 115, max 1,428 (re-measure after Whisper).
- **Container quirks:** 59 mp4 have `frames = 0` (TRUE 53, Veritas 6; durations up to 922 s). 3 Veritas videos have rotation −90. `veritas_export/videos/12576.mp4` has 2 frames.
- **Tokens per claim, median / p99 / max (Veritas with estimated transcript), and train tokens per round (both clients):**

  | Option | TRUE | Veritas | Train/round |
  |---|---|---|---:|
  | A 1 fps ≤ 8 fr 448² | 1,120 / 2,026 / 3,658 | 1,160 / 2,468 / 3,576 | 7.77M |
  | B 1 fps ≤ 16 fr 336² | 1,240 / 2,178 / 3,802 | 1,305 / 2,826 / 3,791 | 8.59M |
  | C 1 fps ≤ 16 fr 448² (recommended) | 2,107 / 3,034 / 4,666 | 2,144 / 4,424 / 5,519 | 13.16M |
  | D 1 fps ≤ 32 fr 336² | 2,361 / 3,322 / 4,954 | 2,271 / 5,024 / 6,095 | 13.67M |
  | E 1 fps ≤ 32 fr 448² | 4,087 / 5,050 / 6,682 | 3,422 / 8,306 / 9,551 | 21.59M |
  | Qwen cookbook 2 fps ≤ 768 fr 360×420 | 8,336 / 51,611 / 71,770 | 6,305 / 49,495 / 84,624 | 74.99M |
  | Processor default at 2 fps, native res | 37,360 / 703,154 / 3,607,136 | 18,800 / 341,128 / 792,152 | 419.21M |

- **GPU-time estimate (not measured):** assumes 1,000–1,500 train tokens/s on the A6000; C ≈ 2.4–3.7 h per round; phase 2 upper bound = 40 passes over both train sets (P2.4, P2.6 ×3, P2.7) ≈ 98–146 h for C, plus about 5% eval.
- **Duplicates vs test (loader splits):** TRUE: 21 train records (20 groups; 15 REFUTE, 6 SUPPORT) and 2 dev records (REFUTE). Veritas: `veritas:79367` (train, SUPPORT) shares a video with a test claim; no dev overlaps.
  - The uniform rule (same normalized text OR shared video) drops exactly these records: Veritas has no text duplicates with test.
  - Splits used by every run (flag on, 2026-11-30): TRUE 2,222 / 247 / 433, Veritas 4,343 / 333 / 464.

## Label audit (2026-11-30; TRUE paper from `sota/`, VeriTaS paper v2, scratch script on local data)

- **TRUE** (paper read in full: `sota/Pioneering Explainable Video Fact-Checking with a New Dataset and Multi-role.pdf`, AAAI 2025):
  - Labels are Snopes ratings. Articles with ambiguous ratings such as "unproven" were excluded at collection.
  - The paper's binary grouping is exactly the loader's: True = True, Mostly True, Correct Attribution (1,097); False = False, Miscaptioned, Mixture, Fake, Mostly False (1,828).
  - The Fig. 2 caption gives False-side counts that sum to 1,813 (False 1,062, Miscaptioned 268, Mixture 305, Fake 52, Mostly False 126). The local data sum to 1,828 (False 1,071, Mixture 307, Miscaptioned 270, Mostly False 127, Fake 53). The totals agree.
  - Partial ratings (Mixture, Mostly True, Mostly False): 534 claims (18.3%).
  - Claims date from 2016–2024. The paper says videos are under 5 minutes, but 5 local mp4 are over 300 s.
  - The paper reports that False claims are shorter and have lower entropy (Fig. 3a–b, p ≤ 1e-5): a text cue.
  - Evaluation in the paper: binary, accuracy and precision / recall / F1 of the True class, on a 433-claim test set.
    - 3MFact with web search (GPT-4o-mini + MiniCPM-V 2.6): accuracy 79.63%, True-class F1 78.85% (Table 5; Table 3 prints 73.85% for the same row, which does not match its P and R).
    - Closed-book VLMs: MiniCPM-V 2.6 accuracy 62.73%, Video-LLaVA 44.11%.
- **Veritas** (VeriTaS v2, https://arxiv.org/html/2601.08611v2, plus `claims.json`):
  - Properties on [−1, 1]: (1) media authenticity, (2) media contextualization, (3) veracity, (4) context coverage, and (5) integrity = the worst of (2)–(4). Below −1/3 is a Negative decision; 0 is NEI. Evaluation stops early after a Negative decision at (2) or (3).
  - Raters: GPT-5.2, Gemini 2.5 Pro, Claude Sonnet 4.5, Llama 4 Maverick, aggregated by mean; claims whose ratings spread by more than 1 are dropped. Human study (n = 204): integrity MSE 0.034, 3-bin accuracy 97.5%.
  - Rectification (v2): about 32K Intact rewrites of Compromised claims (GPT-5.2, Gemini 2.5 Pro), keeping the media. A shareability check against stylistic shortcuts removed 23.1%; rewrites are re-rated and kept if integrity > 1/3; 17K kept; about 50% of the benchmark is rectified.
  - Sec. 7 says rectified claims "may remain verbose or insufficiently natural", but App. F found no advantage on them for the evaluated (untrained) models.
  - **Local, 5,141 labeled video claims** (loader rules):
    - integrity = min(contextualization, veracity, context coverage) for all 5,141; the stored score equals the mean of the individual ratings for all.
    - Certainty: |score| ≥ 0.9 for 4,178; 2/3 to 0.9 for 933; 1/3 to 2/3 for 30. So 99.4% are at least "rather certain".
    - Raters on the compromising property: 4 for 5,121 claims, 3 for 20. All raters are on the label's side for 3,125 / 3,125 Compromised and 1,946 / 2,016 Intact (96.5%). Max spread 1.0, none above. Rater names are not exported.
    - Compromising property of the Compromised claims: contextualization 2,852 (91.3%), veracity 264 (8.4%), context coverage 9 (0.3%).
    - `validation_complete` and `passes_validation` are false for all 5,141, and `is_ambiguous` is null for all. `text_exposes_verdict` and `media_expose_verdict` are false for originals and null for rectified claims. The flags cannot be used as a filter in this export.
