# Rules, preferences and decisions

## User

- Nguyen Long, PhD researcher. Writes in Vietnamese, so answer in Vietnamese.
- **Working style** (global CLAUDE.md): pragmatic, surgical, minimal diffs.
  - No unrelated refactors, renames or new dependencies.
  - State assumptions.
  - Recommend one option rather than listing many.
  - End each reply with what changed, why, the risks and the next step.
- **Plans and reports** go in `reviews/` as markdown, item by item, each with Lý do / Sửa / Kiểm chứng / Tiêu chí đạt.
  - Docs in Vietnamese use Vietnamese number format (`1.234,5`) and tables.
- **Writing for others:** when producing a document for others, the reply starts with one line "Viết cho: …". That line goes in the reply, never in the file.
- **Plain-text commands:** commands for the user's terminal write every path and value out. No shell variables, no loops.
- **No docstrings and no explanatory comments in code** (user, FedFC 2026-11-25). Only `# noqa` directives.
- **Internal codes:** explain them in plain words in replies (P2.x, N21-style tests, PV7 label DP, ...).
- **Single seed:** evaluate on seed 42 only; the user runs other seeds later. Differences of about 0.01–0.02 are inconclusive.
- **Real full data only:** no smoke runs, no `--limit`, no subsampled runs. Validation is done with scratch scripts in the scratchpad, deleted afterwards.
- **No LLM test runs on the laptop** (user 2026-11-30: "bạn cần dừng việc chạy thử LLM trên laptop").
  - All GPU and model work runs on the server A6000, including Whisper (user 2026-11-29).
  - This covers tiny-model checks and heavy processor/decoding sweeps.
  - Laptop work is limited to code, static checks (pyflakes, compileall) and reading copied-back results. Ask before running anything model-related locally.
- **Privacy is the user's priority in FL.** In FedFC, record-level DP-SGD failed twice (PV4, PV6). Label DP ε 3 (PV7: randomized response on train labels) passed there. Here, label DP is planned as P2.7.

## Rules inherited from FedFC AGENTS.md (apply here)

1. No test files and no `tests/` directory.
2. No checksum or hash checks in the code.
3. No generated run outputs or reports unless explicitly requested. Scratch outputs go to the scratchpad and are deleted.
4. Dataset classes, ingestion, conversion, splits and quality decisions belong to the user. Ask before changing the loader logic or the split policy.
5. Once a behaviour exists, any change to it goes behind a config flag whose default reproduces the old behaviour.
6. Never tune on test; test runs once, at the end. Select on dev.
7. Ask before destructive operations, downloads, or installing models and tools.
8. FL is a simulation. Never claim privacy, DP or secure aggregation for the model unless a DP run passes its criteria; such a claim needs the user's wording.
9. Report per phase: files, commands with real output, pass/fail per criterion, scientific concerns, next phase.

## User decisions (2026-11-29)

- **Repo split:** the LLM track lives in this separate repo. FedFC (`../FedFC`, branch `privacy`) keeps the image paper (CrossTrans, MOCHEG + MMCV) unchanged.
- **Datasets:** video only. Client 1 is TRUE, client 2 is Veritas. MOCHEG and MMCV are not used here.
- **Veritas:** used as client 2 with its bias reported. The claim-text probe (0.777) is the floor, plus a video-shuffle test (P2.5).
  - 2026-11-30, user: "Tôi tin tưởng dataset Veritas". Treat the Veritas labels as reliable; the label audit agrees (04_data_facts, "Label audit"). The risk to report is the confound (Intact claims are almost all rectified rewrites), not label noise.
- **Model:** Qwen2.5-VL-7B-Instruct + LoRA, trained on the server A6000 48 GB. The weight download and `peft` install were approved together with this choice; the user does the server setup.
- **Audio:** Veritas speech is transcribed with Whisper (`openai/whisper-large-v3-turbo`, chosen by Claude, downloaded to the laptop cache). TRUE uses its Deepgram transcripts.
- **Frames:** policy deferred until the TRUE mp4 copy. The mp4 copy is now done (2026-11-29); the decision is open.
- **Allowed here** (dropped in FedFC): an LVLM as the model, and LoRA adapters.

## Never model inputs

- **TRUE:** `rating`, `content` (full Snopes article), `url`, `original_rationales`, `summary_rationales`, `evidences`, `relationship_with_evidence`, `other`, `video_headline`, `video_description`, `video_url`.
- **Veritas:** `verdict` (incl. every explanation and individual rating), `reviews`, `appearances`, `claimants`, all validation flags, `is_rectified`, `variant_id`, `date` / `review_date` (used only for splitting).
- **Allowed inputs:** claim text, video (frames), transcript.
- **Exception, approved 2026-11-30 (explanation plan decision 1):**
  - TRUE `summary_rationales.synthesized_rationale` and the Veritas `verdict` explanations (video authenticity, `context_coverage`, `veracity`) may be read, together with the gold label, as privileged hints. This is allowed only when the frozen base model writes EG2 explanation targets, locally per client.
  - They never enter the model's input in training or prediction.
- **Analysis only:** `is_rectified`, platform, quarter and language may be used to group results (IN3) or as probe targets (IN5). They are never inputs.

## Labels

- **TRUE:** SUPPORT = True, Mostly True, Correct Attribution. REFUTE = False, Mostly False, Mixture, Miscaptioned, Fake.
- **Veritas:** integrity score > 1/3 is SUPPORT (Intact); < −1/3 is REFUTE (Compromised).
- **NEI** (|score| ≤ 1/3, 3 video claims) is excluded from the binary task and is never mapped to REFUTE.

## Do not re-propose

| Item | Why |
|---|---|
| MOCHEG or MMCV as clients here | user: video only (29/11); they stay in FedFC |
| FL algorithms other than FedAvg, FedProx, FedAdam | scope fixed in FedFC (10/11) |
| Smoke or subsampled runs, `--limit`; seeds other than 42 | user rules |
| Selecting runs or checkpoints by test | rule 6 |
| DP-SGD on a low-dimensional part of the model (FedFC "D1"); re-running failed DP-SGD configurations | dropped / failed in FedFC (25/11). Ask before proposing any record-level DP-SGD here |
| ruff; checksum checks; a `tests/` directory | user rules |

- **Not decided, ask first:** retrieval or web search for Veritas (its benchmark setting is open-web search; FedFC dropped RAG because its evidence was oracle).
