# context_claude — context cache for future Claude sessions

Bộ nhớ ngữ cảnh rút gọn cho các phiên làm việc với Claude trên FedFC-LLM. Phiên sau đọc các file này thay vì đọc lại toàn bộ repo. Nội dung viết bằng tiếng Anh cho tiết kiệm token.

- **Last updated:** 2026-11-29. The repo was split out of FedFC (`../FedFC`, branch `privacy`) on the user's request.
  - Moved here: phase 1 code, the plan `reviews/llm_video_plan.md`, and the extracted TRUE and Veritas datasets.
  - Git repo on `master`; initial commit `0054517` covers code only (`*.md` is ignored).
  - The user had already copied the TRUE mp4 folders, so every TRUE claim now has an mp4.
  - Later the same day: P2.0 measured and the phase 2 plan detailed (06_history item 5); no code changes.
  - Then: the plan was rewritten for running on the server A6000, and the phase 2 code was written and checked on the laptop with a tiny model (06_history item 6).
  - 2026-11-30: laptop test runs were stopped (no LLM runs on the laptop from now on). The phase 2 code was committed as `582a90e`, `reviews/runs.md` was written, and `phase2` was fast-forwarded into `master` (06_history items 7–10).
  - 2026-11-30, later: all plans were approved; the explanation and interpretability code went onto branch `explain-interpret`, and the `*.md` files of plans and context are now tracked in git (06_history item 15).
  - 2026-11-30, later: the literature-based improvement plan was written and approved, and its code went onto branch `improve-model` (06_history items 16–17).
  - 2026-11-30, later: `reviews/runs.md` was rewritten as one ordered runbook with step ids A1–F, and the artifact got Fig 3–7 (06_history item 18).
  - 2026-11-30, later: a methodology report was written as a Claude Doc (06_history item 19); no code or plan changes.
  - 2026-11-30, later: the runbook got the server path `/home/jovyan/work/FedFC-LLM`; A2 now fetches into the existing folder instead of cloning (06_history item 21). Veritas lives in `datasets/veritas` on both machines; Whisper skips invalid audio packets (item 22).
  - 2026-11-30, last: `master` is now an empty orphan commit `752a2d1` (main branch); `master` and `improve-model` pushed to GitHub `origin` (item 23).
- **Trust level:** numbers were measured on local data in the session named. Code facts describe the working tree at that time; if a file's mtime is newer, re-check before editing.
- **Update rule:**
  - Any session that changes code, plans or decisions updates the matching file here and the "Last updated" line.
  - Keep 05_status.md short (current state only); history goes to 06_history.md.
  - Add to the "Do not re-propose" list in 01_rules.md whenever the user drops something.

## Read order

| File | When to read | Content |
|---|---|---|
| [01_rules.md](01_rules.md) | Always | User preferences, rules inherited from FedFC, user decisions, never-inputs, do-not-re-propose |
| [05_status.md](05_status.md) | Always | Current state, next steps, open decisions |
| [03_code_state.md](03_code_state.md) | Before touching code | Modules, functions, behaviour |
| [02_environment.md](02_environment.md) | Before running anything | Python env, GPUs, packages, HF cache, tool quirks |
| [04_data_facts.md](04_data_facts.md) | When numbers are needed | Measured dataset statistics and audit results |
| [06_history.md](06_history.md) | Only when the reason for something is needed | Decisions and their origin |

## Project in one paragraph

FedFC-LLM (`C:\Users\hnguyen\Documents\PhD\Code\FedFC-LLM`, PhD project of Nguyen Long) is the LLM track split out of FedFC.

- **Goal:** federated fine-tuning of a video-capable VLM (Qwen2.5-VL-7B-Instruct + LoRA, FedAvg on the LoRA weights only) for claim verification on video data.
- **Clients:** client 1 is TRUE (AAAI 2025; Snopes; English; 2,925 claims with mp4, frames and Deepgram transcripts; binary labels). Client 2 is Veritas (ACL 2026; 108 fact-checkers; 54 languages; the 5,141 labeled video claims; binary Intact / Compromised).
- **Inputs:** claim + video frames + transcript. Veritas transcripts come from Whisper.
- **Known biases:** 2,010 of the 2,016 Veritas Intact video labels are LLM-rewritten claims, and a claim-text-only probe already reaches macro-F1 0.777 on Veritas and 0.640 on TRUE.
- **Not used:** MOCHEG and MMCV. The image-based FedFC paper stays in `../FedFC`.
- **Status:** phase 1 (data) done. Code for training, explanation, interpretability and the improvements is written; nothing has run on the server yet (05_status.md).

## Key documents

- `reviews/llm_video_plan.md` (2026-11-29, Vietnamese): plan of record.
  - §0 audit; §1 inputs, never-inputs, labels, splits.
  - Phase 1: P1.1 loader, P1.2 Whisper (done).
  - Phase 2: P2.0 frames, P2.1 server, P2.2 zero-shot, P2.3 federated LoRA code, P2.4 main run, P2.5 video-use test, P2.6 centralized/local, P2.7 label DP.
  - Open decisions.
- `reviews/runs.md` (2026-11-30, Vietnamese): the full runbook in run order, with laptop [L] and server [S] steps and expected outputs.
  - Phases: A prep, B main runs and analyses, C comparisons and improvements, D test, E resume and code updates, F files to copy back.
  - The plans and the artifact cite its step ids (A1…D2).
- `reviews/explanation_plan.md` (2026-11-30, Vietnamese): part A, explanation generation EG0–EG6, and part B, interpretability IN0–IN5. Approved; code on branch `explain-interpret`; a status table per step.
- `reviews/improvement_plan.md` (2026-11-30, Vietnamese): literature on federated LLM fine-tuning (with sources) and improvement steps I0–I5. Approved; code on branch `improve-model` (`ef5dd10`), with a status table.
- Artifact "Luồng xử lý FedFC-LLM" (https://claude.ai/artifact/HPgdtvHmka8q1kMMPbcAmY, private, version 2 on 2026-11-30).
  - Fig 1 one claim, Fig 2 one FedAvg round, Fig 3 the laptop/server workflow, Fig 4 every run vs B2, Fig 5 where each step acts, Fig 6 the aggregation gap, Fig 7 the explanation pipeline, and the output-file table.
  - It follows `ef5dd10` and the runbook step ids; update it when either changes.
  - Its source file lives in a session scratchpad, not in the repo. A later session reads it by URL (Artifact `read`) before publishing to that URL.
- Claude Doc "FedFC-LLM — Báo cáo phương pháp" (https://claude.ai/artifact/XHvLKY2WtWtP4dtLWAfcN9, private, 2026-11-30, Vietnamese).
  - Problem and notation, architecture diagram, components with formulas, related work table (sources opened 2026-11-30), experimental protocol, I0–I4, risks, sources.
  - It follows `a9817c3`. Edit it only through the Claude Docs connector (read, then update), never by publishing files to that URL.
- `CLAUDE.md`: behavioural guidelines, copied from FedFC.
- FedFC context for background only: `../FedFC/context_claude/`. Its rules for MOCHEG and MMCV do not apply here.
