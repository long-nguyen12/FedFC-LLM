# Environment

## Paths

- **Repo:** `C:\Users\hnguyen\Documents\PhD\Code\FedFC-LLM`. Git, initial commit `0054517` (2026-11-29). Remote `origin` = `https://github.com/long-nguyen12/FedFC-LLM.git` (added by the user; on 2026-11-30 it held only `improve-model`, its default branch). The global `core.autocrlf` converts LF to CRLF on checkout (warning only).
- **Sibling repo:** `../FedFC` (image paper, branch `privacy`).
- **Shared archive folder:** `../Datasets` holds the original zips (`TRUE_Dataset.zip`, `veritas_export.zip`, MMCV, Factify 2, FakeTT, MOCHEG tweets).
- **Data** (gitignored, with `/cache/`, `/outputs/` and media files):
  - `datasets/TRUE_Dataset` (42 GB);
  - `datasets/veritas` (31 GB; renamed from `veritas_export` on 2026-11-30 to match the server).
- **`.gitignore`** is copied from FedFC: it also ignores `*.md` and `docs/`, so `reviews/` and `context_claude/` are not tracked.

## Python

- **Interpreter:** `C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python`, shared with FedFC.
  - Python 3.12.16, torch 2.12.0+cu126, transformers 5.17.0, av 19.0.2.
  - `cv2`, `accelerate` 1.8.1, `safetensors` 0.8.0, PyYAML 6.0.3 and tqdm 4.70.1 are installed.
  - `peft` 0.22.0 was installed with `pip install peft --no-deps` on 2026-11-29 (approved); torch and transformers are unchanged.
  - Not installed: `bitsandbytes`, `flash_attn`, `qwen_vl_utils`, `decord`, `sklearn`.
- **Base Python** `C:/Users/hnguyen/AppData/Local/anaconda3/python` is 3.13.5 (checked 2026-11-30; an older note said 3.9).
  - It has `sklearn` 1.6.1, PyYAML 6.0.2, numpy 2.1.3 and `pyflakes`, but no torch.
  - Lint with `python -m pyflakes src scripts`.
  - `scripts/bias_model.py` (I2) runs here, from the repo root, because config paths are relative.
- Scripts put the repo root on `sys.path` and import `src.…`.
- **Run with `-I` (isolated) when reading downloaded data.**
  - `-I` ignores PYTHONPATH and PYTHONIOENCODING.
  - The console is cp1258, so scripts that print Unicode must call `sys.stdout.reconfigure(encoding="utf-8")`.
- **transformers 5.x:** use `dtype=` (not `torch_dtype=`) in `pipeline` and `from_pretrained`.

## GPUs

- **Laptop:** RTX 1000 Ada, 6 GB.
  - Enough for Whisper large-v3-turbo (peak 3.2 GB, about 7× real time on one 136 s sample).
  - Not enough to train the 7B model.
- **Server:** Linux, one RTX A6000 48 GB, also running the FedFC paper reruns (`../FedFC/reviews/next_runs.md`). Coordinate GPU use with the user.
  - Repo path on the server: `/home/jovyan/work/FedFC-LLM`; data in `/home/jovyan/work/FedFC-LLM/datasets` (user, 2026-11-30); bundle at `/home/jovyan/work/fedfc-llm.bundle`.
  - Folder names are `TRUE_Dataset` / `veritas` on both machines (config `data.veritas_root: datasets/veritas`). Laptop analyses read the data roots from the copied-back `config_used.yaml`, so the names must match on both sides; never override `data.*_root` with server paths.
  - User decision (2026-11-29): all GPU work of this repo runs there, including Whisper. The laptop is only used for code, small-model checks and reading results.
  - Setup is in `reviews/llm_video_plan.md`, section "Chạy trên server" S1–S3: reuse env `fc`, add `av==19.0.2` and `peft==0.22.0 --no-deps`, `snapshot_download` Qwen at the pinned revision, copy `datasets/`.
  - Estimated peak memory (not measured): about 20–25 GiB with gradient checkpointing. `scripts/profile_llm.py` measures it.

## Hugging Face cache (`%USERPROFILE%/.cache/huggingface/hub`, laptop)

- **Full weights:** `openai/whisper-large-v3-turbo` (downloaded 2026-11-29), `Qwen/Qwen3-VL-2B-Instruct` (4.3 GB), plus the FedFC encoders.
- **Config only, no weights:** `Qwen/Qwen2.5-VL-7B-Instruct` (also tokenizer, `preprocessor_config.json`, chat template; enough for offline token counts with `HF_HUB_OFFLINE=1`), Qwen3-VL-4B, Qwen3.5-4B/9B, `openbmb/MiniCPM-V-2_6`, `openai/whisper-small`.
- **Qwen2.5-VL-7B text config:** hidden 3,584, intermediate 18,944, 28 layers, 4 KV heads, max positions 128,000.
  - LoRA on all LLM linear layers: r 8 = 20.2M params (40.4 MB bf16); r 16 = 40.4M params (80.7 MB bf16, 161.5 MB fp32).

## Tool quirks

- Windows `Path.write_text` writes CRLF. Use `write_bytes` or the Write tool for LF files.
- Pass Windows paths (`C:/…`) to Windows Python, not Git-Bash `/c/…` paths.
- Whisper on the laptop prints a symlink warning (Windows Developer Mode is off); it is harmless.
- **Qwen2.5-VL-7B under transformers 5.17** (checked offline 2026-11-29):
  - the checkpoint has no `video_preprocessor_config.json`, so the video processor inherits the image `min_pixels` 3,136 / `max_pixels` 12,845,056, with `do_sample_frames=False` and `fps=None`. Always set the frame policy explicitly;
  - without `VideoMetadata`, `sampled_fps` falls back to 24, which silently gives a wrong `second_per_grid_ts` (MRoPE time positions);
  - the pyav loader takes the frame count from `stream.frames` (0 in 59 of our mp4);
  - the vision MLP also names its layers `gate_proj`/`up_proj`/`down_proj`. Restrict LoRA with a `language_model` regex; r 16 on the LLM = 40,370,176 params;
  - `Yes` = 9454 and `No` = 2753 are single tokens; `SUPPORT`/`REFUTE` are 2 tokens each;
  - the forward accepts `logits_to_keep`; SDPA and gradient checkpointing are supported.
