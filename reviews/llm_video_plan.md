# FedFC-LLM: finetune VLM bằng LoRA, federated, chỉ dữ liệu video

- **Ngày:** 29/11/2026.
- **Repo:** `FedFC-LLM`, nằm cạnh `FedFC`. Repo này được tách khỏi FedFC ngày 29/11; lúc đầu là nhánh `llm-video`, nhánh đó đã xoá. Bài hiện tại (CrossTrans, MOCHEG + MMCV) ở `FedFC`, nhánh `privacy`, giữ nguyên.
- **Mục tiêu:** finetune một VLM bằng LoRA theo kiểu federated trên hai bộ fact-checking video. Repo này không dùng MOCHEG và MMCV.
- **Sinh lời giải thích và interpretability:** kế hoạch riêng ở `reviews/explanation_plan.md` (30/11), đã duyệt và đã có code.
- **Cải thiện model:** kế hoạch riêng ở `reviews/improvement_plan.md` (30/11), dựa trên các nghiên cứu về fine-tune LLM theo kiểu federated. Đang chờ duyệt. Bước I0 phải code trước P2.4.

## Quyết định của bạn (29/11)

| Mục | Quyết định |
|---|---|
| Dataset | chỉ video: client 1 TRUE, client 2 Veritas; bỏ MOCHEG và MMCV |
| Veritas | làm client 2 và báo bias: probe chỉ đọc text là mức sàn, đo thêm bằng phép xáo video |
| Model | Qwen2.5-VL-7B-Instruct + LoRA, train trên A6000 48 GB của server |
| Âm thanh | Veritas được chép lời bằng Whisper; TRUE dùng transcript Deepgram có sẵn |
| Frame | để sau, khi bạn đã chép thư mục video mp4 của TRUE (đã chép xong ngày 29/11; còn chờ bạn chốt; đề xuất ở P2.0) |

**Được dùng trong repo này** (ở FedFC đã bỏ): LVLM làm model và LoRA.

## 0. Audit dữ liệu (đo ngày 29/11 trên file đã tải)

### TRUE (`datasets/TRUE_Dataset`)

| Mục | Số |
|---|---:|
| Claim | 2.925 (train_val 2.492, test 433); id trong các file `.txt` khớp đúng với các file JSON |
| Nhãn | SUPPORT 1.097 (True, Mostly True, Correct Attribution), REFUTE 1.828 (False, Mostly False, Mixture, Miscaptioned, Fake) |
| Frame có sẵn | `.jpeg` trong `<split>_output/<id>/`, tối đa 7 frame, độ phân giải thấp (ví dụ 320×180); 11 claim không có frame nào |
| Video mp4 (bạn chép vào ngày 29/11) | `<split>_video/<id>.mp4`, đủ 2.925 file, đều đọc được; 2.845 file có tiếng; trung vị 47,7 s (train_val) / 45,0 s (test); p99 284,1 / 271,0 s; dài nhất 922,4 s; 5 video trên 300 s; tổng 58,5 giờ |
| Transcript (Deepgram) | rỗng ở 979 claim (152 trong test) |
| Nền tảng | Twitter/X 1.068, YouTube 835, TikTok 514, Facebook 159, các nền tảng khác ít hơn |
| Probe chỉ đọc text claim (TF-IDF + hồi quy logistic, train_val → test) | macro-F1 0,640 (từ) / 0,636 (ký tự) |
| Claim test trùng nguyên văn với train_val (split chính thức) | 22 nhóm; cả 22 cùng nhãn; chỉ 6 nhóm có frame giống hệt |

### Veritas (`datasets/veritas_export`)

| Mục | Số |
|---|---:|
| Claim | 27.000, mỗi quý 1.000, từ 2020Q1 đến 2026Q3. Hai quý 2026Q2 và 2026Q3 **không có nhãn** |
| Claim có video | 5.959 (5.574 chỉ có video, 385 có cả video và ảnh) |
| Claim video có nhãn | 5.144. Compromised 3.125; Intact 2.016, trong đó **2.010 là câu LLM viết lại** (`is_rectified`); NEI 3 |
| Cặp claim gốc và bản viết lại | `variant_id` không ghép được cặp nào trong bản export (mỗi id chỉ xuất hiện một lần). 79 video dùng chung giữa claim hai nhãn khác nhau, đều trong cùng một split |
| Ngôn ngữ của claim | 27% claim có hơn 10% ký tự không phải ASCII (đa ngôn ngữ) |
| Video | 5.886 file đều đọc được; 5.865 có tiếng; trung vị 34,2 s, p90 131,6 s, p99 264,2 s, dài nhất 918 s; tổng 90,5 giờ âm thanh |
| Probe chỉ đọc text claim (train ≤ 2025Q3 → test 2025Q4–2026Q1) | macro-F1 0,761 (từ) / 0,777 (ký tự). Đặc trưng mạnh nhất: "the video shows", năm cũ (2017–2021) → Intact; "recent", "2025" → Compromised |
| Trùng với TRUE | 0 URL bài review trùng; Veritas chỉ có 27 bài từ Snopes |
| Video dùng chung giữa train và test | 1 |

## 1. Đầu vào, nhãn, split

**Đầu vào của model** (cả hai client): claim + video (frame) + transcript.

**Không bao giờ đưa vào model:**
- TRUE: `rating`, `content` (toàn văn bài Snopes), `url`, `original_rationales`, `summary_rationales`, `evidences`, `relationship_with_evidence`, `other`, `video_headline`, `video_description`, `video_url`.
- Veritas: `verdict` (gồm các explanation), `reviews`, `appearances`, `claimants`, mọi cờ kiểm định, `is_rectified`, `variant_id`.
- **Ngoại lệ (bạn duyệt 30/11):** rationale của TRUE và explanation trong `verdict` của Veritas được đọc làm gợi ý lúc tạo target lời giải thích (bước EG2 trong `reviews/explanation_plan.md`). Chúng vẫn không bao giờ vào input của model, cả khi train lẫn khi dự đoán.

**Nhãn:**
- TRUE: theo nhóm ở mục 0 (Mixture vào REFUTE, đúng như TRUE gán). MOCHEG không có trong repo này, nên không còn xung đột với nhãn NEI của MOCHEG.
- Veritas: điểm integrity > 1/3 → SUPPORT (Intact), < −1/3 → REFUTE (Compromised). 3 claim NEI không nằm trong bài toán nhị phân (quy tắc 8: NEI không bao giờ thành REFUTE).

**Split:**
- TRUE: test là split chính thức. Dev là 10% của train_val, chia phân tầng theo nhãn, seed 42; các claim trùng text luôn nằm cùng một split. Kết quả: train 2.243 (REFUTE 1.413 / SUPPORT 830), dev 249 (157 / 92), test 433 (258 / 175).
- Veritas: train ≤ 2025Q3: 4.344 (2.685 / 1.659); dev 2025Q4: 333 (202 / 131); test 2026Q1: 464 (238 / 226).

## Pha 1: dữ liệu (xong, commit `0054517`)

### P1.1 Loader `src/data/video_claims.py`

- **Lý do:** cần một nguồn duy nhất cho record, nhãn và split của hai bộ video, tách hẳn khỏi pipeline CrossTrans.
- **Sửa:**
  - `VideoClaim(record_id, claim, label, transcript, videos, frames, group)`;
  - `load_true(root, dev_fraction=0.1, seed=42)` đọc frame (`<split>_output/<id>/*.jpeg`, theo thứ tự số), và mp4 nếu thư mục `<split>_video/` có mặt;
  - `load_veritas(root, transcripts)` nhận dict tên file → transcript, và báo lỗi khi thiếu.
- **Kiểm chứng:** chạy trên toàn bộ dữ liệu bằng script scratch; số lượng như ở mục 1; id không trùng; không thiếu file nào; dev và train của TRUE không có claim trùng text; pyflakes sạch.
- **Tiêu chí đạt:** đạt.

### P1.2 Chép lời `scripts/transcribe_videos.py`

- **Lý do:** Veritas có tiếng nhưng không có transcript. TRUE có transcript, nên cần transcript cho Veritas để hai client cùng loại đầu vào.
- **Sửa:**
  - Whisper `openai/whisper-large-v3-turbo` (đa ngôn ngữ, đã tải về cache);
  - âm thanh đọc bằng `av` và đổi về 16 kHz mono;
  - chia đoạn 30 s, chỉ chép lời (không dịch);
  - video không có tiếng → "";
  - cứ 100 video thì ghi file một lần, và chạy lại sẽ bỏ qua các video đã xong.
- **Kiểm chứng (4 video thật):**
  - video không có tiếng → "";
  - tiếng Hindi → chép đúng chữ Devanagari;
  - lời bài hát → chép đúng;
  - một video chỉ có nhạc → "Thank you. Thank you. …" (Whisper tự bịa khi không có lời nói).

  GPU dùng tối đa 3,2 GB.
- **Lệnh:** chạy trên server (bạn quyết 29/11), xem mục S4 của phần "Chạy trên server". Trên laptop, ước tính mất khoảng 13 giờ (7 lần thời gian thực).
- **Tiêu chí đạt:** 5.886 khóa trong `cache/veritas_transcripts.json`. Sau khi chạy, tôi đo tỉ lệ transcript lặp lại (tỉ lệ nén zlib > 2,4, ngưỡng Whisper dùng để phát hiện câu bịa). Nếu vượt 5%, bạn quyết cách xử lý.

## Pha 2: train (chờ)

**Thứ tự:** mọi bước dùng GPU chạy trên server A6000 48 GB, theo phần "Chạy trên server" ở cuối file: S1–S3 chuẩn bị → S4 Whisper → S5 kiểm bộ nhớ và tốc độ (P2.1) → S6 các run P2.2, P2.4, P2.5, P2.6, P2.7. Code của P2.1–P2.7 đã viết (29/11) và đã kiểm trên laptop bằng một model nhỏ cùng kiến trúc (P2.3).

### P2.0 Chốt cách lấy frame

- **Lý do:**
  - Cả hai client đều đã có mp4, nên dùng chung một cách lấy frame cho cả hai.
  - Không thể dùng mặc định của processor (đo ngày 29/11). Checkpoint Qwen2.5-VL-7B không có `video_preprocessor_config.json`, nên với transformers 5.17 video processor nhận `max_pixels` 12.845.056 của ảnh, kèm `do_sample_frames=False` và `fps=None`. Nghĩa là mọi frame được đưa vào đều giữ độ phân giải gốc. Kể cả khi chỉ lấy 2 fps, một claim TRUE trung vị đã tốn 37.360 token.
- **Đo (29/11):**
  - Phạm vi: toàn bộ 8.066 claim có nhãn và 7.961 video của chúng, bằng script scratch.
  - Cách đo: metadata đọc bằng `av`. Số token tính đúng theo `smart_resize` và `sample_frames` của transformers 5.17. Text đếm bằng tokenizer Qwen2.5-VL-7B (chỉ dùng tokenizer, chưa tải weight).

  | Mục | TRUE | Veritas |
  |---|---|---|
  | Cạnh ngắn của video (trung vị / p90) | 720 / 1.080 px | 480 / 874 px |
  | Độ dài video (trung vị / p99 / max) | 47,1 / 282,9 / 922,3 s | 36,0 / 267,9 / 300,0 s (video 918 s thuộc một claim không có nhãn) |
  | Số video mỗi claim | 1 | 1 video: 4.953 claim; 2 video: 187; 4 video: 1 |
  | Token của claim (trung vị / max) | 25 / 123 | 27 / 274 |
  | Token của transcript (trung vị / p99 / max) | 64 / 965 / 2.575 | chưa có (chờ Whisper). Ước tính theo tốc độ của TRUE (3,09 token mỗi giây video): 115 / 869 / 1.428 |
  | mp4 có `frames = 0` trong container | 53 | 6 |
  | Video bị xoay (rotation −90) | 0 | 3 |

  Prompt của P2.2 tốn thêm 37 token. Mỗi video tốn thêm 2 token đánh dấu.
- **Các phương án:**
  - Phương án nào cũng dùng chung cho hai client, và lấy frame đều trên toàn bộ video, không cắt.
  - Token mỗi claim = video + claim + transcript + prompt. Riêng Veritas, phần transcript đang là số ước tính.

  | Phương án | Token mỗi claim TRUE (trung vị / p99 / max) | Token mỗi claim Veritas (trung vị / p99 / max) | Token train mỗi round (2 client) | Giờ mỗi round | Cả pha 2, cận trên |
  |---|---|---|---:|---:|---:|
  | A. 1 fps, ≤ 8 frame, ≤ 448×448 px | 1.120 / 2.026 / 3.658 | 1.160 / 2.468 / 3.576 | 7,8 triệu | 1,4–2,2 | 58–86 giờ |
  | B. 1 fps, ≤ 16 frame, ≤ 336×336 px | 1.240 / 2.178 / 3.802 | 1.305 / 2.826 / 3.791 | 8,6 triệu | 1,6–2,4 | 64–96 giờ |
  | **C. 1 fps, ≤ 16 frame, ≤ 448×448 px (đề xuất)** | 2.107 / 3.034 / 4.666 | 2.144 / 4.424 / 5.519 | 13,2 triệu | 2,4–3,7 | 98–146 giờ |
  | D. 1 fps, ≤ 32 frame, ≤ 336×336 px | 2.361 / 3.322 / 4.954 | 2.271 / 5.024 / 6.095 | 13,7 triệu | 2,5–3,8 | 101–152 giờ |
  | E. 1 fps, ≤ 32 frame, ≤ 448×448 px | 4.087 / 5.050 / 6.682 | 3.422 / 8.306 / 9.551 | 21,6 triệu | 4,0–6,0 | 160–240 giờ |
  | Cookbook của Qwen: 2 fps, ≤ 768 frame, ≤ 360×420 px | 8.336 / 51.611 / 71.770 | 6.305 / 49.495 / 84.624 | 75,0 triệu | 13,9–20,8 | không khả thi |
  | Mặc định của processor, lấy 2 fps, độ phân giải gốc | 37.360 / 703.154 / 3.607.136 | 18.800 / 341.128 / 792.152 | 419,2 triệu | — | không khả thi |

  - Cột "Giờ mỗi round" là **ước tính**, chưa đo. Giả định khi train trên A6000 đạt 1.000–1.500 token/giây (LoRA, bf16, gradient checkpointing). P2.1 sẽ đo tốc độ thật và cập nhật bảng.
  - "Cả pha 2" tương đương 40 lượt qua train của hai client: P2.4, run tập trung của P2.6, hai run cục bộ của P2.6 (gộp lại bằng một lượt) và P2.7, mỗi run tối đa 10 round hoặc epoch. Chưa tính eval (thêm khoảng 5%) và các seed khác.
- **Đề xuất: C.** Cấu hình: `video.fps: 1`, `video.max_frames: 16`, `video.min_pixels: 3136`, `video.max_pixels: 200704`.
  - Frame lấy đều trên toàn video, nên không phải cắt video hay cắt transcript. Claim dài nhất khoảng 5.519 token, vừa bộ nhớ khi train (P2.1 kiểm).
  - Mức 448×448 px giữ được chữ trên màn hình: caption, logo, ngày tháng. Đây thường là bằng chứng cho các claim miscaptioned. Video 16:9 thành 336×588 px.
  - 16 frame cho video có độ dài trung vị (36–47 s) nghĩa là khoảng 1 frame mỗi 2–3 s.
- **Vì sao không chọn phương án khác:**
  - A và B rẻ hơn khoảng 35–40%, nhưng chỉ có 8 frame, hoặc video 16:9 chỉ còn 252×448 px. Nếu P2.1 đo được dưới 1.000 token/giây thì chuyển sang A.
  - D tốn ngang C, nhưng đổi độ phân giải lấy số frame.
  - E tốn gấp 1,6 lần C.
  - Không dùng 7 frame JPEG có sẵn của TRUE, vì Veritas không có loại frame này. Nếu chỉ TRUE dùng chúng, ảnh của hai client khác kiểu nhau, và model có thể nhận ra client từ ảnh.
- **Kiểm chứng:**
  - Các số trên đã đo.
  - Sau khi chạy Whisper, đo lại số token Veritas với transcript thật.
- **Tiêu chí đạt:**
  - Bạn chốt phương án.
  - Claim dài nhất của mỗi client chạy được forward + backward (P2.1).

### P2.1 Môi trường server

- **Lý do:** model 7B chỉ train được trên A6000.
- **Sửa:** các bước S1–S3 của phần "Chạy trên server":
  - env `fc` với đúng phiên bản như laptop (torch 2.12.0, transformers 5.17.0, av 19.0.2, peft 0.22.0). Lý do: cách lấy frame và số token ở P2.0 phụ thuộc phiên bản transformers;
  - model Qwen ở revision đã ghim, kèm Whisper;
  - 73 GB dữ liệu;
  - attention `sdpa`: không có `flash_attn`, nhưng SDPA của PyTorch đã có kernel flash cho A6000.
- **Kiểm chứng:** S5, chạy `scripts/profile_llm.py` lúc A6000 không chạy việc khác. Thay cho script scratch ở bản plan trước, vì script phải chạy trên server.
  - Nạp model bf16, gắn LoRA r 16, bật gradient checkpointing như config.
  - Tìm claim dài nhất của mỗi client bằng cách đếm token từ metadata (`claim_tokens`, khớp đúng với processor, xem P2.3). Chạy forward + backward cho claim đó và ghi bộ nhớ đỉnh.
  - Trên 50 claim train đầu tiên của TRUE, đo số claim/giây của bộ nạp dữ liệu và số token/giây khi train và khi eval. Không ghi file.
- **Tiêu chí đạt:**
  - `peak_reserved_gib` của claim dài nhất dưới 44 GiB;
  - bộ nạp dữ liệu nhanh hơn GPU (S5);
  - cập nhật cột giờ ở P2.0. Nếu dưới 1.000 token/giây thì chuyển sang phương án A.

### P2.2 Baseline zero-shot (không có LoRA)

- **Lý do:** cần mức sàn của chính model gốc với cùng prompt, để biết LoRA thêm được bao nhiêu.
- **Sửa:**
  - Prompt cố định, viết bằng tiếng Anh, giống nhau cho hai client. System prompt là mặc định của chat template. Phần user gồm các video của claim, sau đó là:

    ```text
    Transcript: {transcript, hoặc "(none)" nếu rỗng}
    Claim: {claim}
    Is the claim accurate? Answer Yes or No.
    ```

    Phần cố định, kể cả token đáp án, tốn 37 token (đã đo).
  - Đáp án: `Yes` → SUPPORT, `No` → REFUTE.
    - Mỗi đáp án là 1 token (id 9454 và 2753, đã kiểm bằng tokenizer).
    - Không dùng `SUPPORT`/`REFUTE` làm đáp án, vì mỗi từ bị tách thành 2 token.
  - Nhãn là đáp án có logit lớn hơn, tại vị trí ngay sau `<|im_start|>assistant\n`. Cách này tất định và không cần parse.
  - Code: `kind=zero_shot` trong `scripts/run_llm.py` (lệnh ở S6). Run này nạp model gốc, không gắn LoRA, chấm dev và test một lần.
- **Kiểm chứng:** macro-F1 và accuracy trên dev và test của từng client.
- **Tiêu chí đạt:** chỉ báo cáo, không có ngưỡng.

### P2.3 Code federated LoRA

- **Lý do:** đây là phần chính của repo.
- **Sửa (đã viết ngày 29/11; chỉ thêm file mới; loader `src/data/video_claims.py` giữ nguyên):**
  - `configs/llm_video.yaml`: YAML, giống FedFC. Mỗi run ghi lại `config_used.yaml`.
    - Giá trị mặc định là phương án C (P2.0) và bộ siêu tham số đề xuất (quyết định 4). Cả hai còn chờ bạn xác nhận; muốn đổi thì chỉ sửa config hoặc override.
    - Loại run chọn bằng `kind`: `federated`, `centralized`, `local_true`, `local_veritas`, `zero_shot`. Không dùng khoá `local_client=true` như FedFC, vì YAML đọc chữ `true` thành kiểu bool.
  - `src/config.py`: đọc config và override `khoá.con=giá trị`, theo cách của FedFC. Khoá không có trong config thì báo lỗi.
  - `src/model/qwen_video.py`: lấy frame, dựng prompt, gọi processor, chấm điểm Yes/No.
  - `src/federated/fedavg_lora.py`: train local, FedAvg, eval, chọn checkpoint, label DP (P2.7), chạy tiếp khi run bị dừng.
  - `scripts/run_llm.py` chạy một run; `scripts/profile_llm.py` cho P2.1; `scripts/perceptual_llm.py` cho P2.5.
  - Model: Qwen2.5-VL-7B bf16 frozen. LoRA r 16, alpha 32, dropout 0,05 trên các lớp tuyến tính của phần LLM. Vision tower frozen.
  - **Chạy tiếp sau khi dừng:**
    - mỗi round lưu adapter trước, rồi mới ghi `history.json`;
    - `--resume` nạp adapter của round cuối và chạy tiếp.
    - Kết quả giống hệt chạy liền một mạch, vì seed của từng round chỉ phụ thuộc (seed, client, round), và AdamW khởi tạo lại mỗi round.
- **Các điểm phải làm đúng.** Mỗi điểm ứng với một vấn đề đã đo ngày 29/11.
  1. **Lấy frame bằng code riêng, không dùng loader pyav của transformers.**
     - Loader đó lấy tổng số frame từ `stream.frames`, mà trường này bằng 0 ở 59 mp4. Code riêng tính tổng số frame từ thời lượng × fps.
     - Frame lấy đều theo thời gian trên toàn video. Video có ít hơn 4 frame thì lấy hết (có 1 video như vậy, chỉ 2 frame).
     - Xoay frame theo `frame.rotation` (3 video Veritas).
     - Truyền `VideoMetadata` (fps gốc, tổng số frame, chỉ số các frame đã lấy) kèm `do_sample_frames=False`. Nếu thiếu metadata, processor dùng `sampled_fps` = 24, làm `second_per_grid_ts` (vị trí thời gian trong MRoPE) sai mà không báo lỗi.
  2. **LoRA chỉ gắn vào LLM.**
     - `target_modules` là regex trên `language_model.layers.*.(q|k|v|o|gate|up|down)_proj`.
     - Lý do: MLP của vision tower cũng có tên `gate_proj`, `up_proj`, `down_proj`. Nếu khai báo theo tên, LoRA bị gắn cả vào vision tower.
  3. **Bộ nhớ:**
     - `logits_to_keep=1`, để chỉ tính logit ở vị trí đáp án thay vì 152.064 logit cho mọi vị trí;
     - gradient checkpointing với `use_reentrant=False`;
     - mỗi bước 1 claim (không padding), tích luỹ gradient qua 16 claim.
  4. **Train local:**
     - AdamW, lr 1e-4 không đổi, weight decay 0, clip gradient 1,0;
     - optimizer khởi tạo lại đầu mỗi round;
     - loss là cross-entropy trên hai logit `Yes` và `No`;
     - 1 epoch local mỗi round;
     - thứ tự dữ liệu xáo bằng `random.Random(f"{seed}:{client}:{round}")`.
  5. **FedAvg:**
     - trọng số theo số claim train: TRUE 2.243, Veritas 4.344, tức 0,34 / 0,66;
     - chỉ trọng số LoRA (40,4 triệu tham số) rời client.
  6. **Chọn checkpoint:**
     - sau mỗi round, eval trên dev của hai client;
     - chọn theo trung bình macro-F1 dev của TRUE và của Veritas, với patience 3;
     - lưu adapter LoRA mỗi round;
     - test chấm một lần ở cuối, bằng checkpoint đã chọn.
- **Kiểm chứng trên laptop (29–30/11, script scratch, đã xoá):**
  - Laptop không chứa nổi model 7B, nên dùng một Qwen2.5-VL tí hon khởi tạo ngẫu nhiên: cùng kiến trúc, 2 lớp, cùng processor.
  - Chạy trên claim thật, gồm claim TRUE có video `frames = 0` và claim Veritas có 2 video. Chạy trên GPU laptop, ở chế độ deterministic.

  | Mục | Kết quả |
  |---|---|
  | Fingerprint 2 batch × 2 round, chạy 2 lần | adapter giống hệt từng bit; history và score test giống hệt. Đạt |
  | Chạy 1 round rồi `--resume` lên 2 round, so với chạy liền 2 round | adapter và `metrics.json` giống hệt. Đạt |
  | Số tham số train, trên config 7B thật (meta device, không cần weight) | 40.370.176 trong 392 tensor, 0 tham số vision, fp32. Đạt |
  | State gửi lên server | chỉ có khoá LoRA. Đạt |
  | `second_per_grid_ts` | bằng 2 / fps thực của các frame đã lấy: processor cho 5,875 với 16 frame trên 47 s. Đạt |
  | Video bị xoay | frame gốc của `12773.mp4` nằm ngang; sau khi xoay, người đứng thẳng. Đạt |
  | `claim_tokens` so với processor | khớp ở 2 claim dài nhất của tập con: 2.771 token (claim có video `frames = 0`) và 3.877 token (claim 2 video). Đạt |
  | Các kiểu run | chạy hết federated, centralized, local_true, local_veritas, zero_shot và label DP. P2.5 khớp `metrics_dev.json`; profile chạy được. Đạt |
  | Label DP ε 3 trên toàn bộ train | lật nhãn 5,04% (TRUE) và 4,30% (Veritas), kỳ vọng 4,74%. Đạt |

- **Chưa kiểm**, vì bạn yêu cầu dừng chạy thử trên laptop (30/11):
  - Đường đầu vào (giải mã → frame → processor) trên đủ 8.066 claim, nghĩa là đủ 59 video `frames = 0` và video 2 frame. Bài kiểm này bị dừng giữa chừng, không lưu kết quả. Mới có 1 trong 59 video `frames = 0` chạy hết đường đầu vào.
  - Mọi số đo trên model 7B thật (bộ nhớ, tốc độ, chất lượng): đo ở S5 và S6 trên server.
  - Toàn bộ claim sẽ được giải mã lần đầu ở run zero-shot (dev và test) và ở round 1 của FedAvg (train). Nếu có video lỗi, run dừng và báo tên file; sửa xong thì chạy `--resume`.
- **Ghi chú:** transformers in cảnh báo "per-frame pixel cap". Với config này, mức giới hạn đó là 11.289.600 px mỗi frame, lớn hơn nhiều so với `max_pixels` 200.704, nên bật hay tắt cũng không đổi kết quả. transformers đã ghim ở 5.17.0, nên không cần sửa code.
- **Tiêu chí đạt:** đạt các mục đã kiểm. Các mục chưa kiểm chuyển sang S5 và S6.

### P2.4 Run chính `llm_fedavg_s42`

- **Lý do:** kết quả chính của repo.
- **Sửa:** dùng một bộ siêu tham số cố định, không grid: lr 1e-4, tối đa 10 round, patience 3. Các số này cần bạn duyệt.
- **Kiểm chứng:** macro-F1 dev và test từng client.
- **Tiêu chí đạt:**
  - Veritas test > 0,777 (probe văn phong) và TRUE test > 0,640;
  - cả hai cao hơn P2.2.

### P2.5 Model có dùng video và transcript không

- **Lý do:** bias của Veritas (probe 0,777) và bài tiếng Thổ Nhĩ Kỳ (chỉ đọc claim đạt 0,721 so với 0,729 khi đủ đầu vào) cho thấy model có thể bỏ qua video.
- **Sửa:**
  - trên dev, xáo video giữa các claim 5 lần, rồi xáo riêng transcript 5 lần. Plan cũ ghi 1 lần cho transcript; code dùng 5 lần như N21, để có độ lệch chuẩn so với nhiễu;
  - mỗi claim nhận video (hoặc transcript) của một claim khác, chọn bằng `random.Random(f"42:{client}:{loại}:{lần}")`, như N21;
  - chỉ xáo trong cùng client và cùng split. Với Veritas, mỗi claim được xáo nguyên bộ video của nó (có claim 2 hoặc 4 video);
  - script: `scripts/perceptual_llm.py` (lệnh ở S6). Script dừng nếu macro-F1 dev khi chưa xáo khác `metrics_dev.json`;
  - P(video) và P(transcript) là mức giảm macro-F1, giống N21.
- **Kiểm chứng:** P(video) theo từng client và theo nhóm nhãn.
- **Tiêu chí đạt:** P(video) > 0 vượt nhiễu của 5 lần xáo. Nếu không đạt thì bài chỉ được viết "model dựa chủ yếu vào claim và transcript".

### P2.6 So sánh FL với train tập trung và train cục bộ

- **Lý do:** cần đối chứng cho phần federated (giống J1).
- **Sửa:** `llm_centralized_s42` (gộp hai client) và `llm_local_true_s42` / `llm_local_veritas_s42`, cùng siêu tham số.
- **Kiểm chứng:** cùng bảng kết quả với P2.4.
- **Tiêu chí đạt:** chỉ báo cáo.

### P2.7 Label DP ε 3 (sau P2.4)

- **Lý do:** privacy là ưu tiên của bạn. PV7 (đổi ngẫu nhiên nhãn trước khi train) không phụ thuộc model.
- **Sửa:** áp lại logic của `_label_dp` cho record video.
- **Kiểm chứng và tiêu chí đạt:** như PV7: dev ≥ P2.4 − 0,05 ở cả hai client.

## Chạy trên server (A6000 48 GB)

- **Quyết định (29/11):** mọi việc dùng GPU chạy trên server, gồm Whisper và P2.1–P2.7. Laptop chỉ dùng để viết code, kiểm chứng bằng model nhỏ và đọc kết quả.
- **Lệnh để chép và chạy** nằm ở `reviews/runs.md` (30/11), đủ mọi bước theo thứ tự chạy, từ chép code tới test. File đó không dùng heredoc hay biến shell, và mỗi lệnh kiểm tra đều kèm kết quả mong đợi. Phần dưới đây giữ lý do, ước tính và tiêu chí.
- **Cách chạy:** giống FedFC (`../FedFC/reviews/next_runs.md`).
  - Server Linux, bash, env `fc`, đứng ở thư mục repo FedFC-LLM.
  - Mỗi việc chạy trong một cửa sổ `tmux`, để không dừng khi mất SSH.
  - Code luôn dùng GPU số 0. Muốn dùng GPU khác thì thêm `CUDA_VISIBLE_DEVICES=1` vào đầu lệnh.

### S0. Bộ nhớ GPU (ước tính; S5 đo số thật)

| Phần | Bộ nhớ |
|---|---:|
| Weight bf16: 8.292.166.656 tham số (đã đếm từ config) | 15,4 GiB |
| LoRA fp32, gradient, trạng thái AdamW: 40.370.176 tham số × 16 byte | 0,6 GiB |
| Activation ở claim dài nhất (khoảng 5.500 token), có gradient checkpointing | khoảng 4–5 GiB |
| Vision tower (frozen, không lưu activation) và phần dư của allocator | khoảng 1–3 GiB |
| **Tổng** | **khoảng 20–25 GiB** |

- **Gradient checkpointing phải bật.** Nếu tắt, mỗi lớp giữ activation của mọi token, kể cả bản fp32 của đầu vào LoRA, nên claim dài nhất cần khoảng 50 GiB chỉ riêng activation (ước tính). Như vậy không vừa 48 GB.
- **Chạy cùng FedFC:** một run FedFC đọc cache đã đầy cần khoảng 6–10 GB, còn lúc lấp cache cần tới khoảng 18 GB (`../FedFC/reviews/next_runs.md`). Chỉ chạy song song khi bộ nhớ trống trong `nvidia-smi` lớn hơn `peak_reserved_gib` đo ở S5 cộng thêm 4 GiB. Nếu không đủ, chạy lần lượt.

### S1. Code và môi trường

- Repo chưa có remote (quyết định 6), nên chép code lên server bằng một git bundle (`reviews/runs.md` A1–A2). Bundle chứa mọi branch; để chạy chỉ cần `src/`, `scripts/` và `configs/`.
- Dùng lại env `fc` mà FedFC đang dùng trên server (cùng phiên bản với laptop, `../FedFC/reviews/next_runs.md` mục 0.2), rồi cài thêm hai gói:

  ```bash
  conda activate fc
  pip install av==19.0.2
  pip install peft==0.22.0 --no-deps
  python -c "import av, peft, torch, transformers; print(av.__version__, peft.__version__, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
  ```

  - Lệnh cuối phải in `19.0.2 0.22.0 2.12.0+cu126 5.17.0 NVIDIA RTX A6000`.
  - `--no-deps` giữ nguyên torch và transformers, nên FedFC không bị ảnh hưởng.
  - Cả hai bản đều trùng với laptop (peft 0.22.0 được cài vào `fc` trên laptop ngày 29/11).

### S2. Model

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", revision="cc594898137f460bfe9f0759e9844b3ce807cfb5"))
print(snapshot_download("openai/whisper-large-v3-turbo"))
EOF
```

- Qwen khoảng 16,6 GB, Whisper khoảng 1,6 GB.
- Code nạp Qwen với `local_files_only=True` và đúng revision ghi ở `model.revision` trong config. Đây là revision có tokenizer và processor đã đo ở P2.0.

### S3. Dữ liệu

| Thư mục trên server | Dùng cho | Dung lượng |
|---|---|---:|
| `datasets/TRUE_Dataset` | client 1 | 42 GB |
| `datasets/veritas_export` | client 2 | 31 GB |

- Giữ nguyên tên thư mục, vì đường dẫn đã ghi trong `configs/llm_video.yaml`.
- Ổ đĩa:
  - dữ liệu 73 GB, model khoảng 18 GB;
  - mỗi run train ghi tối đa 10 adapter × 161,5 MB, tức khoảng 1,6 GB;
  - tổng dưới 110 GB cho cả 6 run.

### S4. Whisper (P1.2)

```bash
tmux new -s whisper
conda activate fc
python -B scripts/transcribe_videos.py --videos datasets/veritas_export/videos --out cache/veritas_transcripts.json
```

- GPU cần khoảng 3–4 GB (laptop đo được 3,2 GB), nên chạy song song với FedFC được.
- Thời gian trên A6000 chưa đo; trên laptop ước tính khoảng 13 giờ.
- Nếu bị ngắt, chạy lại đúng lệnh trên: script bỏ qua những video đã xong.
- Chạy xong, chép `cache/veritas_transcripts.json` về laptop vào cùng đường dẫn. Tôi sẽ kiểm đủ 5.886 khoá và đo tỉ lệ transcript lặp (P1.2).

### S5. Kiểm bộ nhớ và tốc độ (P2.1)

```bash
python -B scripts/profile_llm.py --config configs/llm_video.yaml
```

- Chạy sau S4 (cần transcript Veritas), lúc GPU không chạy việc khác.
- Script chỉ in JSON ra màn hình, không ghi file:
  - với claim dài nhất của mỗi client (tìm trên cả ba split): số token, bộ nhớ đỉnh, thời gian một lượt forward + backward;
  - với 50 claim train đầu tiên của TRUE: số claim/giây của riêng bộ nạp dữ liệu, số token/giây khi train và khi eval.
- Gửi tôi JSON này. Tiêu chí:
  - `peak_reserved_gib` của claim dài nhất dưới 44 GiB;
  - `loader_claims_per_second` lớn hơn số claim/giây khi train (khoảng `train_tokens_per_second` / 2.100). Nếu không, tăng `data.num_workers` (mặc định 8);
  - nếu `train_tokens_per_second` dưới 1.000, chuyển sang phương án A (`video.max_frames=8`), như đã ghi ở P2.0.

### S6. Các run

Mỗi run chạy trong một cửa sổ `tmux`, theo thứ tự trong bảng:

| # | Bước | Lệnh | Thời gian (ước tính, theo P2.0) |
|---|---|---|---|
| 1 | P2.2 zero-shot | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_zero_shot kind=zero_shot` | chỉ eval dev + test, dưới 1 giờ |
| 2 | P2.4 FedAvg | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_s42` | tối đa 10 round × 2,4–3,7 giờ |
| 3 | P2.5 xáo video và transcript | `python -B scripts/perceptual_llm.py --run outputs/llm_fedavg_s42` | 11 lượt eval dev, khoảng 1 giờ |
| 4 | P2.6 train tập trung | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_centralized_s42 kind=centralized` | như FedAvg |
| 5 | P2.6 cục bộ TRUE | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_local_true_s42 kind=local_true` | khoảng 1/3 FedAvg |
| 6 | P2.6 cục bộ Veritas | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_local_veritas_s42 kind=local_veritas` | khoảng 2/3 FedAvg |
| 7 | P2.7 label DP ε 3 | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_label_dp_eps3_s42 privacy.label_dp.epsilon=3` | như FedAvg |

- **Nếu run dừng giữa chừng** (mất điện, hết bộ nhớ khi chạy chung GPU): `python -B scripts/run_llm.py --resume outputs/llm_fedavg_s42`, thay tên run tương ứng. Run chạy tiếp từ round cuối đã lưu và cho kết quả giống hệt khi chạy liền một mạch (đã kiểm trên laptop, P2.3).
- **Override** viết dạng `khoá.con=giá trị`. Khoá gõ sai thì lệnh báo lỗi ngay, không chạy âm thầm với config cũ.
- **Mỗi run tạo `outputs/<run_id>/` gồm:**
  - `config_used.yaml`;
  - `history.json`, ghi sau mỗi round: macro-F1 dev, loss train, token/giây, bộ nhớ đỉnh;
  - `adapters/round_XX.safetensors`: LoRA toàn cục sau mỗi round;
  - `metrics_dev.json`, `metrics_test.json`, `metrics.json`: kết quả của round đã chọn;
  - `scores_dev.json`, `scores_test.json`: logit Yes/No của từng claim;
  - `privacy.json`, chỉ có ở run label DP;
  - `perceptual_dev.json`, do P2.5 tạo.
- Chạy xong mỗi run, chép `outputs/<run_id>/` về laptop (bỏ `adapters/` cũng được). Tôi sẽ đọc kết quả và cập nhật plan.

## Quyết định (bạn duyệt 30/11: "tôi đồng ý với các kế hoạch của bạn")

| # | Quyết định | Đã chốt | Đã làm |
|---|---|---|---|
| 1 | Cách lấy frame (P2.0) | C: 1 fps, tối đa 16 frame, tối đa 448×448 px, dùng cho cả hai client | mặc định trong `configs/llm_video.yaml` |
| 2 | TRUE: 21 record train (20 nhóm) và 2 record dev trùng nguyên văn claim với test | loại 23 record này khỏi train và dev; giữ nguyên test | cờ `data.drop_test_duplicates`, commit `c4464ce`. Config đặt `true`; config không có khoá thì giữ hành vi cũ (quy tắc 5). Loader không đổi |
| 3 | Veritas: claim train `veritas:79367` dùng chung video với 1 claim test | loại claim train này | cùng cờ với mục 2 |
| 4 | Siêu tham số P2.4 | LoRA r 16, alpha 32, dropout 0,05; AdamW, lr 1e-4 không đổi; batch hiệu dụng 16; 1 epoch local mỗi round; tối đa 10 round; patience 3 | mặc định trong config |
| 5 | Chạy Whisper ở đâu | trên server, mục S4 (quyết 29/11) | `reviews/runs.md` bước A6 |
| 6 | Track `*.md`, thêm remote | track `reviews/*.md`, `context_claude/*.md` và `CLAUDE.md`; remote do bạn quyết | thêm các dòng `!` vào `.gitignore` (30/11) |

**Số claim sau khi loại bản trùng:** TRUE train 2.222 / dev 247 / test 433; Veritas train 4.343 / dev 333 / test 464. Trọng số FedAvg vẫn là 0,34 / 0,66.

## Bước tiếp theo

1. **Bạn:** chuẩn bị server theo S1–S3 (`reviews/runs.md` A1–A5): chép repo, cài `av` và `peft` vào env `fc`, tải model, chép dữ liệu.
2. **Bạn:** chạy Whisper theo S4 (`reviews/runs.md` A6), rồi chép `cache/veritas_transcripts.json` về laptop.
3. **Tôi:**
   - kiểm đủ 5.886 khoá;
   - đo tỉ lệ transcript lặp (tỉ lệ nén zlib > 2,4);
   - đo lại số token Veritas với transcript thật.
4. **Bạn:** chạy A7 (`profile_llm.py`, mục S5), A8 (`check_llm.py`, 13 dòng `PASS`) và A9 (`check_improve.py`, 18 dòng `PASS`) trong `reviews/runs.md`, rồi gửi tôi output. **Tôi:** kiểm tiêu chí P2.1 và cập nhật cột giờ ở P2.0.
5. **Bạn:** chạy phần B, C, D của `reviews/runs.md` theo thứ tự (các run của S6, giải thích, interpretability, cải thiện). Chạy xong mỗi bước thì chép kết quả về laptop. **Tôi:** đọc kết quả, cập nhật plan và context.
6. Các quyết định 1–6 đã được duyệt ngày 30/11 (bảng ở trên).
