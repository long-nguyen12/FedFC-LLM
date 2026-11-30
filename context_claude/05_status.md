# Status (2026-11-30)

- **Repo:**
  - `master` = `582a90e` (phase 2 training code).
  - Branch `explain-interpret` holds the explanation and interpretability code, the test-duplicate filter and the tracked `*.md` files. HEAD is on that branch; it is not merged.
  - No remote.
- **Where things run (user):** all GPU work runs on the server A6000 48 GB. There are no LLM runs on the laptop (01_rules). Nothing has run on the server yet; Whisper has not been run.
- **All plan decisions are approved** (user 2026-11-30: "tôi đồng ý với các kế hoạch của bạn"):
  - main plan 1–6: frame option C; drop test duplicates (`data.drop_test_duplicates: true`); hyperparameters; Whisper on the server; track `*.md`. A remote is still the user's call;
  - explanation plan part A 1–6 and part B 1–4.
- **Code status:**
  - training (phase 2) is complete;
  - explanation and interpretability code is complete for EG0–EG4 and IN0–IN4 (03_code_state);
  - not written: IN5 (optional probes, last) and the EG5 rating sheet (needed only at the end).
  - Laptop checks are static and formula-only. The real-model check is `scripts/check_llm.py` on the server (runs.md 5b, 13 PASS lines).

## Next steps (commands in `reviews/runs.md`)

1. **User, server:**
   - S1–S4: env, model, data, Whisper;
   - copy the transcripts back;
   - run 5 (profile) and 5b (check); send both outputs.
2. **Claude:** check the transcripts (5,886 keys; zlib ratio > 2.4 share) and the profile/check outputs; update the GPU-hour columns of P2.0.
3. **User:** runs 1–7 (run 2 with `interpretability.update_conflict=true`), then steps 9–11. Copy results back after each.
4. **Claude:** read the results; run `scripts/analyze_llm.py` (step 12); update the plans and context.
5. **In progress (user request 2026-11-30):** read the literature on federated fine-tuning of LLMs and plan improvements to the current model.

## Open user decisions

- Whether to merge `explain-interpret` into `master`, and whether to add a remote.
