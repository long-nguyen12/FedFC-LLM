# Code state (working tree, 2026-11-30)

Phase 1 is commit `0054517`. Phase 2 code is commit `582a90e`: it was committed on branch `phase2`, then fast-forwarded into `master` (user request 2026-11-30). Both branches point at `582a90e`.

**Branch `explain-interpret`** (from `master` at `582a90e`, 2026-11-30, user allowed branching and commits). Not merged into `master`.

| Commit | Content |
|---|---|
| `051aba1` | EG0, IN0, IN4c |
| `c4464ce` | `data.drop_test_duplicates` |
| `e36a3e8` | IN1, IN2, IN3, IN4a–b, EG4 faithfulness |
| `d8ff360` | EG2 targets, extended `check_llm.py` |
| later commit | `.gitignore` now tracks `CLAUDE.md`, `reviews/*.md`, `context_claude/*.md` |

Details are in the sections at the end of this file.

**Branch `improve-model`** (from `explain-interpret` at `b72c9d9`, 2026-11-30): commit `ef5dd10` holds the improvement-plan code. Not merged. Details are in the section "Improvement-plan code" at the end.

## Layout

- `src/__init__.py`, `src/data/__init__.py`, `src/model/__init__.py`, `src/federated/__init__.py` (empty).
- `src/data/video_claims.py`: loaders for both clients (unchanged by phase 2).
- `scripts/transcribe_videos.py`: Whisper transcription.
- Phase 2:
  - `configs/llm_video.yaml`, `src/config.py`;
  - `src/model/qwen_video.py`, `src/federated/fedavg_lora.py`;
  - `scripts/run_llm.py`, `scripts/perceptual_llm.py`, `scripts/profile_llm.py`.

## `configs/llm_video.yaml` and `src/config.py`

- **Top-level keys:** `kind` (`federated` | `centralized` | `local_true` | `local_veritas` | `zero_shot`), `run_id` (null → `<kind>_<UTC timestamp>`), `seed` 42, `output_root` `outputs`.
- **`data`:** `true_root`, `veritas_root`, `veritas_transcripts` (`cache/veritas_transcripts.json`), `num_workers` 8.
- **`model`:** `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
- **`video`** (option C): `fps` 1, `max_frames` 16, `min_pixels` 3136, `max_pixels` 200704.
- **`lora`:** r 16, alpha 32, dropout 0.05.
- **`training`:** `rounds` 10 (FL rounds, or epochs for centralized/local), `patience` 3, `learning_rate` 1e-4, `weight_decay` 0, `accumulation` 16, `max_grad_norm` 1.0, `gradient_checkpointing` true.
- **`privacy.label_dp.epsilon`:** null.
- **Overrides:** `apply_overrides` takes `key.path=value`, parsed with `yaml.safe_load` (as in FedFC). It raises `ValueError` for a path that is not already in the config.
- The local TRUE client is chosen with `kind=local_true`, because PyYAML parses the word `true` as a bool.

## `src/model/qwen_video.py`

- **Constants:** `QUESTION` "Is the claim accurate? Answer Yes or No.", `EMPTY_TRANSCRIPT` "(none)", `MIN_FRAMES` 4, `LORA_TARGETS` (regex on `language_model.layers.N.{self_attn.[qkvo]_proj, mlp.(gate|up|down)_proj}`).
- **Model and processor:**
  - `load_processor` / `load_model`: local files only, pinned revision, bf16, sdpa, `device_map={"": device}`;
  - `add_lora`: non-reentrant gradient checkpointing, then PEFT LoRA (adapters in fp32);
  - `answer_ids`: `[No, Yes]` = `[2753, 9454]`; tuple unpacking fails if either is not one token;
  - `answer_logits`: `use_cache=False`, `logits_to_keep=1`; returns float logits of `[No, Yes]` at the last position.
- **Frames:**
  - `frame_count`: the transformers 5.17 `sample_frames` formula;
  - `_plan`: rate = `average_rate` or `guessed_rate`; duration from the stream, else the container; total = `stream.frames`, or `round(duration × rate)` when that is 0;
  - `read_video`: sequential decode with `thread_type="AUTO"` and indices `int(i·total/count)`. A target takes the first frame whose time since the first frame is ≥ `(index − 0.5)/rate`. Frames are rotated with `np.rot90(…, round(frame.rotation / 90))` and padded with the last frame. Returns `VideoMetadata(total_num_frames, fps, height, width, duration, frames_indices)`.
- **Inputs:**
  - `prompt`: one `{"type": "video"}` per video, then `Transcript: …\nClaim: …\n<QUESTION>`, chat template with the generation prompt;
  - `claim_tokens`: token count from metadata only (no decoding), used by the profile script;
  - `ClaimInputs`: processor call with `do_sample_frames=False` and `size={shortest_edge, longest_edge}`; returns `(dict of tensors, label)`;
  - `claim_loader`: `DataLoader(batch_size=None, num_workers=…)`.

## `src/federated/fedavg_lora.py`

- **Copied from FedFC:** `seed_everything` (plus `CUBLAS_WORKSPACE_CONFIG` default `:4096:8`), `keep_probability`, `randomized_response`, `classification_metrics` (2 classes).
- **`label_dp`:** one randomized-response release per client, rng `label_dp:{seed}:{client}`; dev and test labels are never changed.
- **Data:** `client_names` (both clients, or the one named in `local_<client>`); `load_clients` (reads Veritas transcripts only when Veritas is used).
- **Weights:**
  - `lora_state` / `load_lora`: the named trainable params, as fp32 CPU copies;
  - `fedavg`: weighted by train-claim count (TRUE 2,243, Veritas 4,344).
- **`local_epoch`:**
  - order and torch seed from `Random(f"{seed}:{client}:{round}")`;
  - AdamW is created fresh each round;
  - cross-entropy on `[No, Yes]`;
  - the loss is divided by the true size of each accumulation group, then clip and step;
  - returns loss, optimizer steps, tokens and seconds.
- **`evaluate`:** inference mode; per-claim logits; prediction is Yes when its logit is strictly larger.
- **Selection:** `_selection` keeps the first strictly greater dev mean macro-F1 (FedFC rule); patience counts rounds since the best.
- **`_execute`:**
  - zero_shot evaluates the base model only;
  - otherwise each round saves `adapters/round_XX.safetensors` before appending to `history.json` (written via a `.tmp` file and replace);
  - after the loop, the best round's adapter is loaded and dev and test are evaluated once (`_finish`), writing `metrics_{dev,test}.json`, `metrics.json` and `scores_{dev,test}.json`.
- **`run`:** checks `kind` and `run_id`; creates the folder with `exist_ok=False`; writes `config_used.yaml`.
- **`resume`:** restarts from `config_used.yaml` and `history.json`. Per-round seeds and the per-round AdamW reset make it identical to an uninterrupted run.

## Phase 2 scripts

- **`run_llm.py`:** either `--config FILE [key.path=value …]` or `--resume RUN_DIR` (no overrides with `--resume`).
- **`perceptual_llm.py --run RUN_DIR`** (P2.5):
  - DRAWS 5 and SEED 42 for both videos and transcripts; donor ≠ self, drawn with `Random(f"42:{client}:{kind}:{draw}")`; a claim's whole video tuple is swapped;
  - stops if the unpermuted dev macro-F1 differs from `metrics_dev.json`;
  - writes `perceptual_dev.json` (draws, mean, std, score, normalized, per-class score).
- **`profile_llm.py --config FILE [overrides]`** (P2.1): prints JSON only.
  - Longest claim per client by `claim_tokens` over all splits, with forward + backward peak allocated/reserved memory.
  - On the first 50 TRUE train claims (`THROUGHPUT_CLAIMS`): loader claims/s, train and eval tokens/s.

## `src/data/video_claims.py`

- **Constants:**
  - `REFUTE 0`, `SUPPORT 1`;
  - `TRUE_SUPPORT` / `TRUE_REFUTE` rating sets;
  - `VERITAS_DEV "2025Q4"`, `VERITAS_TEST "2026Q1"`.
- **`VideoClaim(record_id, claim, label, transcript, videos, frames, group)`:** frozen dataclass.
  - `record_id`: `true:<id>` / `veritas:<claim_id>`.
  - `videos`: tuple of mp4 paths.
  - `frames`: tuple of TRUE jpeg paths (empty for Veritas).
  - `group`: TRUE platform or Veritas quarter, for analysis only.
- **`load_true(root, dev_fraction=0.1, seed=42)`** returns `{"train", "dev", "test"}`.
  - `test` = `test/*.json` (official).
  - `train` / `dev` come from `train_val/*.json`. Records are grouped by normalized claim text (lower-case, whitespace collapsed) and stratified by the label of the group's first record, with `random.Random("true_dev:42")`. Groups are added until 10% of each label is reached.
  - Frames: `<split>_output/<id>/*.jpeg`, sorted numerically.
  - mp4: `<split>_video/<id>.mp4` if it exists. All 2,925 exist now; the same-named subfolders in `*_video/` are empty and ignored.
  - Transcript: `video_information.video_transcript`, "" if missing.
  - An unknown rating raises `ValueError`.
- **`quarter(entry)`:** `YYYYQn` from `review_date`, falling back to `date`.
- **`load_veritas(root, transcripts)`** returns `{"train", "dev", "test"}`.
  - Keeps claims with ≥ 1 video and integrity |score| > 1/3. Images of video+image claims are not used.
  - Quarters: 2026Q1 → test, 2025Q4 → dev, earlier → train. A labeled claim after 2026Q1 raises `ValueError`. Unlabeled 2026Q2–Q3 are skipped by the score filter.
  - `transcripts`: dict from mp4 file name to text. A missing key raises `KeyError`, so there is no silent run without transcripts. Texts of several videos are joined with "\n", and empty ones are skipped.
- **Verified 2026-11-29** on all data, at the new location:
  - counts as in 04_data_facts.md;
  - ids unique; no missing files;
  - no TRUE dev/train text overlap;
  - pyflakes clean.

## `scripts/transcribe_videos.py`

- **Usage:** `--videos DIR --out FILE [--model openai/whisper-large-v3-turbo] [--batch-size 8]`.
- **`samples(path)`:** decodes audio with `av`, resamples to 16 kHz mono float32. Returns None without an audio stream.
  - Since 2026-11-30 it demuxes packet by packet and skips packets that raise `av.error.InvalidDataError`, printing `<file>: skipped N invalid audio packets` (the server run crashed on one such packet). Output is bit-identical to the old `container.decode` loop on files without bad packets (checked on 3 Veritas mp4).
- **`transcribe(asr, path, batch_size)`:** HF ASR pipeline with `chunk_length_s=30` and `generate_kwargs={"task": "transcribe"}` (no translation). A video without audio gives "".
- **`main()`:**
  - fp16 on CUDA;
  - resumes by skipping file names already in `--out`;
  - writes the JSON every 100 videos and at the end, through `<out>.tmp` + replace.
- **Verified on 4 real Veritas videos:** silent → ""; Hindi → Devanagari; song lyrics; a music-only clip → "Thank you. Thank you. …" (Whisper hallucination, measured after the full run).
- Not yet run on the full set. TRUE mp4 are not transcribed: TRUE uses its Deepgram transcripts (decision 29/11).

## Test-duplicate filter (commit `c4464ce`)

- `fedavg_lora.drop_test_duplicates(splits)` drops a train or dev record whose normalized claim text (lower-case, whitespace collapsed) equals a test claim, or that shares a video file name with a test claim. Test is untouched.
- `load_clients` applies it when `cfg["data"].get("drop_test_duplicates", False)`. The config sets it to `true`; a config without the key keeps the old behaviour.
- Result: TRUE 2,222 / 247 / 433 (21 train + 2 dev dropped); Veritas 4,343 / 333 / 464 (`veritas:79367` dropped). Verified on the full data.

## Interpretability and EG2 code (commits `e36a3e8`, `d8ff360`)

- **`qwen_video.py` refactor (no behaviour change for claims with videos):**
  - `chat(processor, videos, text)`, `prompt` built on it, and `encode(processor, text, frames, metadata, video)`. With no frames, `encode` makes a text-only processor call.
  - `ClaimInputs` and `claim_loader` take an optional `text=prompt` callable.
  - `generate_text(..., prefix=())` is the greedy generator; `explain` wraps it.
  - `judge(model, processor, answers, device, claim, text)`: Yes/No from claim + explanation only.
- **`fedavg_lora.lora_inner(b1, a1, b2, a2)`** = trace((B1ᵀB2)(A2A1ᵀ)), shared by `update_conflict` and IN4a.
- **`interpret_llm.py` analyses** (`check` / `occlusion` / `ablation` / `lora`):
  - `occlusion` (IN1):
    - per claim, the margin m = logit(Yes) − logit(No) with full input;
    - video units: zero the rows `[offset + pair·h·w, offset + (pair+1)·h·w)` of `pixel_values_videos`, with the seconds of the pair;
    - transcript units: drop each sentence (split on `.!?` and newlines);
    - claim units: drop each whitespace word;
    - effect = m_full − m_occluded;
    - summary: share of |effect| per modality, the same per label, and the mean of the largest |effect|.
  - `ablation` (IN2): `no_video`, `no_transcript`, `claim_only`, next to the run's full dev macro-F1.
  - `lora` (IN4a–b):
    - norms of s·B·A per module type and per layer (28);
    - 12 groups (all, 7 types, 4 layer blocks) switched off by zeroing `lora_B`, with dev macro-F1 and its drop;
    - `all_off_scores` must equal the zero-shot logits.
- **`analyze_llm.py`** (laptop, JSON only):
  - `groups` (IN3): TRUE platform/language; Veritas quarter, rewritten (`is_rectified`), language. Groups under 30 claims are flagged.
  - `faithfulness` (EG4): an explanation "quotes" a transcript sentence if LCS recall ≥ 0.6 and the sentence has ≥ 4 words; a hit means that sentence is in the top 3 by |effect|. A visual mention (regex) counts as a hit if the video share of |effect| is ≥ 1/3.
- **`explanation_targets.py`** (EG2):
  - teacher prompt = transcript + claim + "A fact-checker rated this claim as {accurate|not accurate}. Their notes…" + instruction;
  - hints: TRUE `synthesized_rationale`; Veritas video authenticity + `context_coverage` + `veracity` explanations;
  - filters: outside-source regex, 20–120 tokens, `judge` must give the gold label;
  - writes `{out}_all.json` every 100 claims and resumes; then `{out}` (kept targets) and `{out}_stats.json` (keep rate per client and label, criteria ≥ 0.7 and gap ≤ 0.1).
- **`check_llm.py`:** 13 PASS lines.
  - It patches `fl.load_clients` and `explanation_targets.load_clients`.
  - The 6 new checks: IN1 pixel-row equivalence, IN1 units, IN2 variants, IN4 norm shapes, IN4 all-off = zero-shot logits, EG2 attempts.
- **Laptop checks (2026-11-30, no LLM):**
  - pyflakes and compileall;
  - `lora_norms` = explicit;
  - group membership; sentence split;
  - `faithfulness` on synthetic JSON;
  - `groups` on 40 real dev records.

## Explanation and interpretability code (2026-11-30, commit `051aba1`)

- **Config:**
  - `explanation.weight` 0.0, where 0 means the old training path even when targets are set;
  - `explanation.max_tokens` 128;
  - `explanation.targets` null; otherwise a JSON file of record_id → explanation text, used for training only;
  - `interpretability.update_conflict` false.
- **`qwen_video.py`:**
  - `EXPLANATION_PREFIX` "\nExplanation:".
  - `explanation_tail(processor, text)`: token ids of "\nExplanation: <text>" + `<|im_end|>`.
  - `_extend(inputs, ids)`: appends token ids; `attention_mask` is filled with 1 and `mm_token_type_ids` with 0, keeping the dtype (the same convention transformers 5.17 generation uses).
  - `explanation_loss(model, inputs, answers, label, tail, weight)`:
    - one forward with `logits_to_keep = len(ids) + 1`; rows `[:-1]` predict `[answer, *tail]`;
    - returns (answer CE on [No, Yes] + weight × mean token CE of the tail, answer CE, tail CE).
  - `explain(model, processor, inputs, answer, max_tokens)`:
    - greedy decoding after `[answer, "\nExplanation:"]`;
    - `do_sample=False`, `repetition_penalty=1.0`, and `temperature/top_p/top_k=None` are passed as kwargs, so Qwen's `generation_config.json` does not apply;
    - stops at `<|im_end|>` or `<|endoftext|>`.
- **`fedavg_lora.py`:**
  - `local_epoch(..., tails=None)` zips the ordered records with the loader. A claim without a tail takes the old answer-only path. Stats gain `explained_claims` and `explanation_loss` only when tails exist.
  - `_explanation_tails` returns None when the weight is 0.
  - `update_conflict(start, states, names, scale)`: cosine of the real weight updates ΔW = s·(BA − B₀A₀) between the two clients, per module type and `all`, via `trace((Bᵢᵀ Bⱼ)(Aⱼ Aᵢᵀ))` in float64, plus `{client}_update_norm`. It runs only for 2 clients and only with the flag on; it adds keys to the history row.
  - `run()` raises when the weight is > 0 without targets, and when the weight is > 0 together with label DP.
  - `load_run(folder)` returns a SimpleNamespace (folder, cfg, selected, names, splits, device, processor, answers, model) with the selected adapter loaded and the model in eval mode.
- **Scripts:**
  - `explain_llm.py --run --split`:
    - three generations per claim (original, video swapped, transcript swapped), always with the run's original prediction (`scores_{split}.json`); swap donors from `perceptual_llm.permuted` with seed `42:{client}:{kind}:0`;
    - consistency = the base model (adapter disabled) reads claim + explanation and its Yes/No matches the prediction;
    - outside-source regex as in the audit; ROUGE-L (own LCS);
    - reference = TRUE `main_rationale` / Veritas video authenticity explanation;
    - memorized 8-gram rate only when targets exist;
    - writes `explanations_{split}.json` and `explanation_metrics_{split}.json`.
  - `interpret_llm.py --run --split --analysis check` (IN0):
    - re-evaluates the split and compares `(logit_no, logit_yes)` exactly with `scores_{split}.json`;
    - writes `interpret_check_{split}.json` and exits non-zero on any mismatch;
    - `ANALYSES` is the dispatch table that IN1/IN2/IN4 will extend.
  - `check_llm.py --config` (server pre-flight, about 15 min):
    - patches `fl.load_clients` to the first 4 train / 2 dev / 2 test claims per client;
    - runs `fl.run` four times (base, update_conflict, weight 0 with targets, weight 0.5), plus a guard run that must raise;
    - then runs IN0 check and explain on base dev;
    - prints 7 PASS/FAIL lines and deletes its temp folder under `outputs/`.
- **Laptop checks (2026-11-30, no LLM):**
  - pyflakes and compileall clean;
  - random-tensor check: trace cosine = explicit ΔW cosine (max diff 1.1e-16);
  - fake-model check of `explanation_loss` alignment (0 when aligned; a shifted control gives answer CE ln 2 and tail CE 20);
  - `_extend` dtypes; ROUGE-L = 10/11 on a hand case.
  - The server check (`check_llm.py`) has not run yet.

## Improvement-plan code (branch `improve-model`, commit `ef5dd10`)

- **Config keys** (absent key = old behaviour, read through `fedavg_lora.option`):
  - `lora.freeze_a`, `lora.rslora`, `lora.dora` (false);
  - `fl.algorithm` (fedavg | fedprox), `fl.prox_mu` 0.01, `fl.weighting` (sample | uniform);
  - `prompt.per_client` (false);
  - `debias.method` (none | poe), `debias.bias_probs` (null).
- **`src/data/dedup.py`:** `normalized`, `drop_test_duplicates`, moved out of `fedavg_lora` (which re-imports them) so that base Python can use them without torch.
- **`qwen_video.py`:**
  - `QUESTIONS` (TRUE "Is the claim true? Answer Yes or No.", Veritas "Does the claim accurately describe the video? Answer Yes or No.");
  - `prompt(..., question=QUESTION)`; `client_prompt` picks the question by the record_id prefix;
  - `add_lora` passes `use_rslora` / `use_dora` and, with `freeze_a`, sets `requires_grad=False` on `.lora_A.` params.
- **`fedavg_lora.py`:**
  - `option`, `prompt_function(cfg)` (used by `local_epoch`, `evaluate`, `explain_llm`, `interpret_llm`), and `lora_scale(cfg)` (α/√r with rsLoRA).
  - `local_epoch(..., bias=None)`:
    - PoE adds the clamped log-probabilities of the bias model to the [No, Yes] logits before CE; evaluation uses the raw logits;
    - FedProx adds μ/2·Σ‖θ − θ_round_start‖², divided by the accumulation group like the loss.
  - `update_conflict(start, states, names, scale, weights)` also returns `aggregation_gap_{type,all}`, with ideal = Σ wₖBₖAₖ and FedAvg = B̄Ā, via `lora_inner`.
  - `_bias(cfg)`; `_frozen_a(model, cfg, adapters)` writes or reads `adapters/frozen_a.safetensors`. A frozen A is merged into the states given to `update_conflict`.
  - FedAvg weights are the sizes or uniform.
  - `run()` refuses:
    - an unknown debias method;
    - PoE without probabilities, with label DP or with explanation targets;
    - an unknown fl algorithm or weighting;
    - FedProx outside kind=federated.
  - `load_run` reloads the frozen A.
- **`interpret_llm.py`:** `content_free` gives the margin of `VideoClaim("<client>:content-free", "N/A", 0, "")`; `lora` uses the frozen A and `lora_scale`.
- **`analyze_llm.py`** (accepts `--bias PATH`):
  - `calibrate`: raw / logit-adjusted (offset log(π/(1−π)), with π = the client's SUPPORT rate on train after dedup, from released labels when label DP is on) / contextual (offset = content-free margin);
  - `conflict`: macro-F1 on the dev claims where the bias model is wrong.
- **`scripts/bias_model.py`** (base Python): TF-IDF char 2–5 (sublinear, min_df 2) + class-balanced logistic regression per client. Train probabilities are out-of-fold (5 stratified folds, seed 42); dev/test come from the full-train model. It writes `{"settings", "summary", "probs": {record_id: [p_no, p_yes]}}`.
- **`scripts/check_improve.py`:** 18 PASS lines, about 25 min on the server.
  - 4 refused configs;
  - 9 short runs (base, poe, prompt, fedprox, uniform, ffa, ffa resumed to 2 rounds, rslora, dora);
  - `content_free`, `lora` on ffa, and `calibrate`.
- **Laptop checks (2026-11-30, no LLM):**
  - pyflakes;
  - gap formula = explicit products (0.4101), and 0 with a shared A;
  - `option` / `prompt_function` / `lora_scale`;
  - prompts with a fake processor;
  - `calibrate` offset −0.5286 for TRUE; `conflict` counts 80;
  - the bias model on the full data (04_data_facts).
