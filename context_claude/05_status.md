# Status (2026-11-30)

- **Repo branches** (none merged; remote `origin` on GitHub has `master` and `improve-model`):

  | Branch | Content |
  |---|---|
  | `master` | `752a2d1`, one empty orphan commit (main branch, user 30/11) |
  | `phase2` | `582a90e`, phase 2 training code (the old `master`) |
  | `explain-interpret` | explanation and interpretability code, test-duplicate filter, tracked `*.md`; up to `b72c9d9` (improvement plan text) |
  | `improve-model` | from `explain-interpret`; commit `ef5dd10` has the improvement-plan code (I0–I4); later commits are docs only (plans, runbook, context); HEAD is here |

- **Where things run (user):** all GPU work runs on the server A6000 48 GB. There are no LLM runs on the laptop (01_rules). Nothing has run on the server yet; Whisper has not been run.
- **All plans are approved:**
  - main plan, explanation plan A and B (user 2026-11-30);
  - improvement plan I0–I5 (user 2026-11-30: "đồng ý kế hoạch cải thiện, hãy viết code lên branch riêng"). I5 stays out of scope until the I2 results exist.
- **Code status:**
  - complete for training, EG0–EG4, IN0–IN4, I0–I4;
  - not written: IN5 (optional) and the EG5 rating sheet (needed at the end).
  - Laptop checks are static and logic-only, plus the bias model on full data (no LLM).
  - Server checks not yet run: `check_llm.py` (13 PASS) and `check_improve.py` (18 PASS).

## Next steps (step ids of `reviews/runs.md`)

1. **User, server (`/home/jovyan/work/FedFC-LLM`), on branch `improve-model`:** A1–A9 (bundle, env, model, Whisper, profile, checks; data already copied to `datasets/`, A5 checks the folder names); copy the transcripts back and send the A7–A9 outputs.
2. **Claude:**
   - check the transcripts (5,886 keys; zlib ratio > 2.4 share) and the A7–A9 outputs; update the GPU-hour columns;
   - run A10 (`scripts/bias_model.py`, laptop); the user copies `cache/bias_probs.json` to the server.
3. **User:** phase B (B1–B9; B2 has `interpretability.update_conflict=true`). **Claude:** B10, then report whether C5 and the C7 runs go ahead (I3c waits for C1).
4. **User:** phase C (C1–C4, C6; C5 and C7 only when Claude says). **Claude:** read the results and choose the configuration.
5. **User:** D1. **Claude:** D2, and the EG5 sheet (not written yet).

## Open user decisions

- Whether and when to merge `improve-model` into the empty orphan `master` (local merge with `--allow-unrelated-histories`; GitHub PRs between them are impossible).
- GitHub default branch: the user switches it to `master` in Settings (no `gh` here).
