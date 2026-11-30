# History (decisions still in effect)

1. (29/11, in FedFC) The user asked to assess the video fact-checking datasets TRUE and Veritas for FedFC.
   - TRUE: usable after an audit.
   - Veritas: half of its labels are LLM rewrites, and it has no evidence (open-web search setting).
   - The user then asked to consider using or fine-tuning an LLM. Recommendation: a separate track with federated LoRA on Qwen2.5-VL-7B. It conflicts with FedFC's fixed architecture and its dropped LVLM/LoRA items.
2. (29/11) The user downloaded both datasets: "tôi muốn tạo nhánh mới cho finetune LLM chỉ sử dụng video, bỏ qua 2 dataset ảnh".
   - Branch `llm-video` created in FedFC.
   - The audit measured the Veritas LLM-rewrite bias (2,010 of 2,016 video Intact labels; text probe 0.777).
   - The user's answers:
     - Veritas as client 2 with its bias reported;
     - Qwen2.5-VL-7B;
     - Whisper for Veritas;
     - frames decided after copying the TRUE videos.
   - Phase 1 code written and verified. Whisper large-v3-turbo downloaded.
3. (29/11) "tách repo này ra so với finetune LLM ra thư mục cha của FedFC. sau đó hãy viết context folder cho nó" →
   - FedFC-LLM created next to FedFC;
   - moved here: `src/data/video_claims.py`, `scripts/transcribe_videos.py`, `reviews/llm_video_plan.md`, and both extracted datasets (same drive, renamed, not copied);
   - FedFC returned to `privacy` and its empty `llm-video` branch deleted (no unique commits);
   - git initialized here; `.gitignore` and `CLAUDE.md` copied from FedFC; this context folder written;
   - the user's TRUE mp4 copy was found complete and measured.
4. (29/11) "commit repo FedFC-LLM" → initial commit `0054517` on `master`: `.gitignore`, `src/`, `scripts/`. The `.md` files stay untracked under the copied `.gitignore`.
5. (29/11) "bạn hãy đọc context của repo và tiếp tục lên kế hoạch" →
   - P2.0 was measured on all labeled data with scratch scripts (deleted afterwards): video metadata, rotation, token counts per frame option, and duplicates vs test;
   - `reviews/llm_video_plan.md` was updated: P2.0 options A–E with recommendation C, P2.1 version pin and throughput check, P2.2 exact prompt and Yes/No tokens, P2.3 files and six must-get-right points, P2.5 shuffle unit, and the open decisions with recommendations;
   - no code was changed; Whisper had not been run yet.
6. (29/11) "bạn hãy sửa kế hoạch chạy trên server GPU A6000 48GB VRAM và triển khai code" →
   - decision: all GPU work runs on the server (Whisper too). The plan got a "Chạy trên server" section (S0 memory estimate, S1 env, S2 model, S3 data, S4 Whisper, S5 profile, S6 runs and resume);
   - phase 2 code written (03_code_state.md); `peft` 0.22.0 installed on the laptop with `--no-deps`;
   - assumptions: option C and the proposed hyperparameters became config defaults, still to be confirmed; the loader was not changed (decisions 2–3 still open);
   - choices made while coding:
     - `kind=local_true|local_veritas` instead of `local_client`, because YAML parses `true` as a bool;
     - P2.5 uses 5 transcript draws (plan said 1), like N21;
     - resume support, because runs take a day each on a shared GPU;
     - `profile_llm.py` lives in `scripts/`, because it must run on the server;
     - overrides with an unknown key now raise an error.
7. (30/11) "bạn cần dừng việc chạy thử LLM trên laptop" → the running full-data input sweep (12 processes) and its waiter were stopped. No `fc` Python process or GPU process was left. Scratch files were deleted. The tiny-model end-to-end check had already finished and passed. The rule "no LLM test runs on the laptop" was added to 01_rules.md.
8. (30/11) "commit code phase 2" → branch `phase2` created from `master` (harness rule: branch before committing on the default branch), commit `582a90e` with the 9 phase 2 files. No `.md` files and no data. `master` is not merged.
9. (30/11) "bạn hãy viết file runs.md để viết các lệnh bằng python cơ bản" → `reviews/runs.md` lists every server step (pip install, model download, data checks, Whisper, profile, the 7 runs, resume, viewing results, files to copy back).
   - Each step is plain `python` / `python -c` commands with no heredoc and no shell variables, plus the expected output of each check.
   - The 9 `python -c` snippets were compile-checked only, not executed.
   - The plan points to this file.
10. (30/11) "merge phase2 vào master" → `git merge --ff-only phase2` on `master` (fast-forward `0054517..582a90e`). HEAD is on `master`. Branch `phase2` was kept, because deleting it was not asked.
11. (30/11) "bạn hãy vẽ sơ đồ: input, xử lý, output cho tôi" → private artifact "Luồng xử lý FedFC-LLM" (https://claude.ai/artifact/HPgdtvHmka8q1kMMPbcAmY).
12. (30/11) "bạn hãy viết kế hoạch cải thiện thêm phần explanation generation" → assumption: it means the VLM writes an explanation with its verdict (new for this repo, not FedFC's evidence-removal XAI).
    - Rationale fields were audited with JSON and the tokenizer only, no model run (04_data_facts).
    - `reviews/explanation_plan.md` was written, and the main plan links to it.
    - Using rationale fields as privileged hints for target creation is a new use of "never input" fields, so the user must approve it (plan decision 1).
13. (30/11) "đồng ý các quyết định của bạn, ngoài ra tôi muốn thêm phần interpreability của model" →
    - read as approving the 6 decisions of the explanation plan (part A). For decision 6, the recommended order was chosen: EG1 early, EG2–EG4 after P2.6/P2.7. The main plan's own open decisions (frame option C, hyperparameters, test-duplicate removal, tracking `*.md`) were not taken as approved;
    - the "never input" exception was recorded in 01_rules and in the main plan;
    - part B (interpretability, IN0–IN5) was added to `reviews/explanation_plan.md` as a plan, with its own 4 open decisions. No code yet.
14. (30/11) "đồng ý, viết code EG0, IN0 và IN4c" → part B decisions approved; code written (03_code_state, last section); runs.md got step 5b (`check_llm.py`), `update_conflict=true` on run 2, and step 9 (IN0, EG1).
    - Choices made while coding:
      - the explanation loss path is in the training code now, so EG3 only needs EG2 targets and a config change;
      - a guard against explanation + label DP;
      - generation kwargs override Qwen's `generation_config.json`;
      - the IN4c cosine is computed on the real weight updates, not on the raw A/B parameters;
      - IN0 ships `--analysis check` only.
    - Laptop: static checks plus pure formula checks (random tensors, a fake model); no LLM was run.
    - Not committed (not asked).
15. (30/11) "lần này hãy thực hiện các bước tiếp theo một cách tự động, tôi đồng ý với các kế hoạch của bạn, bạn có thể tạo branch mới nếu cần và commit code" →
    - all plan decisions taken as approved (main plan 1–6, explanation plan A and B);
    - branch `explain-interpret` with commits `051aba1` (EG0/IN0/IN4c), `c4464ce` (test-duplicate filter, counts verified on the full data), `e36a3e8` (IN1/IN2/IN3/IN4a–b and EG4 faithfulness), `d8ff360` (EG2 and the extended server check);
    - `.gitignore` now tracks `CLAUDE.md`, `reviews/*.md` and `context_claude/*.md`;
    - runs.md got the new steps 9–12; laptop checks were static and pure-logic only.
    - Mid-task, the user added: after this, read the literature on federated LLM fine-tuning and plan improvements (item 16).
16. (30/11) "sau khi thực hiện xong, bạn hãy đọc các nghiên cứu liên quan đến finetune LLM cho Federated Learning và lên kế hoạch cho các bước improve model hiện tại" →
    - web search only, with generic queries, run inline (no subagents);
    - `reviews/improvement_plan.md`, with a literature table and sources.
    - Key findings:
      - FedAvg-on-LoRA aggregation error (FFA-LoRA, FLoRA, FedEx-LoRA, LoRA-FAIR, FRLoRA, FedSA-LoRA), with contrary evidence from FLASC;
      - no single best FL algorithm (OpenFedLLM);
      - prompts help with modality heterogeneity (FedMLLM);
      - no federated video-LLM fine-tuning work was found;
      - claim-only bias (Schuster 2019) with PoE debiasing (Clark 2019, Utama 2020);
      - calibration (Zhao 2021) and logit adjustment (Menon 2021).
    - The plan respects the FedFC scope (FedAvg/FedProx/FedAdam only), so out-of-scope methods are listed under I5 only. Plan only; no code.
17. (30/11) "đồng ý kế hoạch cải thiện, hãy viết code lên branch riêng" →
    - branch `improve-model` from `explain-interpret`; commit `ef5dd10` holds I0–I4 (03_code_state, last section) plus `src/data/dedup.py`; `scripts/check_improve.py` is the server check (18 PASS);
    - the conditional steps (I3b, I3c, I4a, I4b) were coded too, behind flags, so they can run when their conditions hold;
    - the bias model ran on the laptop (sklearn, no LLM), with output only to the scratchpad (deleted): Veritas dev macro-F1 0.819 from claim style alone;
    - the base Python was found to be 3.13.5, not 3.9 (02_environment fixed);
    - runs.md got step 5c and steps 13–16, with resume commands for every new run.
18. (30/11) "hãy viết các lệnh chạy một cách đầy đủ và vẽ các figure mô tả" →
    - `reviews/runs.md` was rewritten as one ordered runbook with step ids:
      - A, prep: git bundle (A1–A2), env, model, data, Whisper, profile, checks A8–A9, bias model on the laptop (A10);
      - B, main runs and analyses, with the laptop analyses in B10;
      - C, comparisons, label DP, explanation and improvements; C5 and C7 are conditional;
      - D, test once; E, resume, progress, and code updates (new bundle + `git pull`); F, files to copy back.
    - The old step numbers (1–16, 5b, 5c) are gone. The three plans now point to the new ids.
    - C5 now follows the plan's condition: PoE runs only when B3 (P2.5) and B5 (IN2) show the claim-style shortcut. D2 runs `calibrate --split test` only if I1 gained ≥ 0.02 on dev.
    - Checks: the 9 `python -c` snippets were compile-checked only; every script path and flag was checked against the argparse code.
    - The artifact was updated in place (version 2):
      - Fig 1–2 use the deduplicated counts;
      - new Fig 3 (laptop/server workflow), Fig 4 (every run vs B2, with its key and condition), Fig 5 (where each step acts on the claim path), Fig 6 (aggregation gap: the FedAvg cross terms give 0.22·(B₁−B₂)(A₁−A₂), zero under FFA-LoRA), Fig 7 (explanation pipeline);
      - Fig 4 replaced the run-kinds table.
    - Committed on `improve-model` when the user asked: "commit lên branch improve-model".
19. (30/11) "bạn hãy đọc repo này và các nghiên cứu liên quan trên internet để tạo ra 1 báo cáo phương pháp cho tôi" → Claude Doc "FedFC-LLM — Báo cáo phương pháp" (README, Key documents). No code or plan changes.
    - Web research inline (search + web-fetch page reads, no research subagents). New findings beyond `reviews/improvement_plan.md`:
      - VeriTaS (ACL 2026): Intact claims are GPT-5.2 / Gemini 2.5 Pro rewrites of Compromised claims; property scores in [−1, 1], negative below −1/3; integrity = the worst of three sub-properties. So integrity is broader than "the claim describes the video", the wording of the I3a Veritas question. Item 20 qualifies this: 91% of the Compromised video claims fail on media contextualization, so the I3a wording fits most of them.
      - TeViD (arXiv 2611.08651, Turkish video fact-checking, Qwen2.5-7B + LoRA r 16, first-token verdict): claim-only 0.721 vs full input 0.729 macro-F1 (McNemar p = 0.734).
      - No federated fine-tuning of a video VLM for fact-checking was found. FedMLLM leaves video to future work; UniFLoW (ICML 2026) covers text, image, speech; the closest video case is federated LoRA on LLaVA-7B for violence detection (arXiv 2510.17651).
      - Verified from full text: OpenFedLLM "no FL algorithm can guarantee the best performance in all scenarios"; FLASC "FFA-LoRA fails to improve over LoRA in both private and non-private settings".
20. (30/11) "tôi đã đưa TRUE paper vào thư mục sota, bạn hãy đọc các nhãn của cả 2 datasets. Tôi tin tưởng dataset Veritas" →
    - Read the TRUE paper (`sota/`, AAAI 2025) in full and the VeriTaS v2 label sections; audited the 5,141 labeled Veritas video claims with a scratch script (deleted). Results: 04_data_facts, "Label audit".
    - The loader's TRUE mapping is the paper's own grouping. Veritas labels are near-unanimous and certain, so the user's trust is supported; the open risk is the confound (Intact ≈ rectified), not label noise (01_rules).
    - The doc was updated: a label table in "Bài toán", the lead and the risk table reframed, a TRUE row for partial ratings, the TRUE-paper metrics (accuracy, True-class F1) under "Độ đo", and the sources.
    - Proposed, not done: report TRUE results by original rating in B10, because 534 claims (18%) carry partial ratings.
21. (30/11) "trên server tôi đã copy hai thư mục veritas và true và thư mục datasets, bạn hãy cập nhật các lệnh chạy"; path given: `/home/jovyan/work/FedFC-LLM/datasets` →
    - `reviews/runs.md`: [S] steps stand in `/home/jovyan/work/FedFC-LLM`. A2 no longer clones (the folder is non-empty): `git init`, `git remote add origin /home/jovyan/work/fedfc-llm.bundle`, `git fetch origin`, `git checkout improve-model`, so E3 `git pull` still works. A5 became an `ls` check of the folder names, with `mv` commands if they are `true` / `veritas`. A10, E3 and F got the server paths.
    - `data.true_root` / `data.veritas_root` are not overridden: laptop analyses (B10, D2) read them from the copied-back `config_used.yaml`.
    - User's `ls -l` of the server `datasets/`: `TRUE_Dataset` (root:users, 9 links) and `veritas` (root:users, `drwxr-sr-x`, 4 links). TRUE has 9 links vs 8 on the laptop (one extra subfolder); the A5 `ls` will show it.
    - User: "không cần lệnh mv, thay tên thư mục trong đó cho tôi" → `configs/llm_video.yaml` `data.veritas_root` is now `datasets/veritas`; runs.md A5/A6 and llm_video_plan.md use `datasets/veritas`; the laptop folder `datasets/veritas_export` was renamed to `datasets/veritas` so A10, B10 and D2 still find the data.
22. (30/11) A6 on the server crashed: `av.error.InvalidDataError` in `avcodec_send_packet()` while decoding the audio of one Veritas mp4 (file not named in the traceback). Laptop facts only said "all readable", never a full audio decode. Fix in `scripts/transcribe_videos.py` `samples()`: skip and report bad packets (03_code_state). Open: which files print the skip line, and whether their size matches the laptop copy (copy corruption vs a bad source file).
23. (30/11) "commit lên branch improve-model và tạo nhánh master trống làm nhánh chính" → items 21–22 committed on `improve-model` (not pushed). Found a GitHub remote `origin` holding only `improve-model` (default branch). Local `master` = `582a90e`, an ancestor of `improve-model`, so moving it loses no commits. An orphan empty `master` cannot take GitHub PRs from `improve-model` (unrelated histories); an empty master that can would need all history rewritten onto an empty root commit (force-push, server re-clone). Asked the user which.
    - User chose: orphan empty `master`, push, make it the default. `master` = `752a2d1` "Empty main branch" (empty tree, no parent; made with `git commit-tree`, working tree untouched); the old `master` commit `582a90e` stays on `phase2`. Pushed `master` and `improve-model` to `origin`.
    - `gh` is not installed (not installed, per rule 7), so the user switches the GitHub default branch in Settings → General.
    - Consequence: no GitHub PR from `improve-model` into `master`; a later merge is local with `git merge --allow-unrelated-histories`.
