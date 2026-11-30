# Status (2026-11-30)

- **Repo branches** (none merged; no remote):

  | Branch | Content |
  |---|---|
  | `master` | `582a90e`, phase 2 training code |
  | `explain-interpret` | explanation and interpretability code, test-duplicate filter, tracked `*.md`; up to `b72c9d9` (improvement plan text) |
  | `improve-model` | from `explain-interpret`; commit `ef5dd10` has the improvement-plan code (I0–I4); HEAD is here |

- **Where things run (user):** all GPU work runs on the server A6000 48 GB. There are no LLM runs on the laptop (01_rules). Nothing has run on the server yet; Whisper has not been run.
- **All plans are approved:**
  - main plan, explanation plan A and B (user 2026-11-30);
  - improvement plan I0–I5 (user 2026-11-30: "đồng ý kế hoạch cải thiện, hãy viết code lên branch riêng"). I5 stays out of scope until the I2 results exist.
- **Code status:**
  - complete for training, EG0–EG4, IN0–IN4, I0–I4;
  - not written: IN5 (optional) and the EG5 rating sheet (needed at the end).
  - Laptop checks are static and logic-only, plus the bias model on full data (no LLM).
  - Server checks not yet run: `check_llm.py` (13 PASS) and `check_improve.py` (18 PASS).

## Next steps (commands in `reviews/runs.md`)

1. **User, server, on branch `improve-model`:**
   - S1–S4: env, model, data, Whisper; copy the transcripts back;
   - then 5 (profile), 5b and 5c (checks); send the outputs.
2. **Claude:** check the transcripts (5,886 keys; zlib ratio > 2.4 share) and the profile/check outputs; update the GPU-hour columns.
3. **User:** runs 1–7 (run 2 with `interpretability.update_conflict=true`, which now also logs the I0 gap), then steps 9–11 and 13–15. Step 16 only for steps whose conditions hold. Copy results back after each.
4. **Claude:**
   - run `scripts/bias_model.py` on the laptop (writes `cache/bias_probs.json`; the user copies it to the server before step 14);
   - run the step 12–14 laptop analyses;
   - decide the step 16 conditions; update the plans and context.

## Open user decisions

- Whether to merge `explain-interpret` and `improve-model` into `master`, and whether to add a remote.
