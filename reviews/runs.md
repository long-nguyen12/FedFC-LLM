# Lệnh chạy FedFC-LLM trên server (A6000 48 GB)

- **Ngày:** 30/11/2026. Mỗi bước dưới đây ứng với một mục trong phần "Chạy trên server" của `reviews/llm_video_plan.md` (S1–S6). Lý do và tiêu chí đạt xem trong plan.
- **Mọi lệnh:**
  - chạy trên server, trong env `fc` (`conda activate fc`);
  - chạy từ thư mục repo FedFC-LLM, tức thư mục có `src/`, `scripts/` và `configs/`;
  - chỉ dùng `python`, không dùng biến shell hay vòng lặp.
- **Việc chạy lâu** (Whisper ở bước 4, các run ở bước 6): mở trong `tmux` để không dừng khi mất SSH.
- **Mỗi lệnh kiểm tra có dòng "Mong đợi".** Nếu kết quả khác, dừng lại và gửi tôi kết quả.

## 1. Cài thêm gói (một lần)

```
python -m pip install av==19.0.2
python -m pip install peft==0.22.0 --no-deps
python -c "import av, peft, torch, transformers; print(av.__version__, peft.__version__, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
```

- Mong đợi: `19.0.2 0.22.0 2.12.0+cu126 5.17.0 NVIDIA RTX A6000`.
- `--no-deps` giữ nguyên torch và transformers mà FedFC đang dùng.

## 2. Tải model (một lần)

```
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', revision='cc594898137f460bfe9f0759e9844b3ce807cfb5'))"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('openai/whisper-large-v3-turbo'))"
python -c "from transformers import AutoProcessor; p = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct', revision='cc594898137f460bfe9f0759e9844b3ce807cfb5', local_files_only=True); print(p.tokenizer.encode('Yes', add_special_tokens=False), p.tokenizer.encode('No', add_special_tokens=False))"
```

- Hai lệnh đầu in ra thư mục model trong cache. Qwen khoảng 16,6 GB, Whisper khoảng 1,6 GB.
- Lệnh thứ ba, mong đợi: `[9454] [2753]`, tức `Yes` và `No` mỗi từ là một token.

## 3. Kiểm dữ liệu TRUE (một lần, sau khi chép `datasets/`)

```
python -c "from src.data.video_claims import load_true; s = load_true('datasets/TRUE_Dataset'); print({k: len(v) for k, v in s.items()}, sum(len(r.videos) for v in s.values() for r in v))"
```

- Mong đợi: `{'train': 2243, 'dev': 249, 'test': 433} 2925`. Số 2925 nghĩa là claim TRUE nào cũng có mp4.
- Veritas được kiểm ở bước 4, vì loader cần transcript.
- Các lệnh kiểm dữ liệu đếm theo loader, chưa loại bản trùng với test.
  - Khi train và chấm, `data.drop_test_duplicates: true` loại 21 claim train và 2 claim dev của TRUE, và 1 claim train của Veritas. Các claim này trùng claim test hoặc dùng chung video với test.
  - Vì vậy các run dùng TRUE 2.222 / 247 / 433 và Veritas 4.343 / 333 / 464.

## 4. Whisper cho Veritas (P1.2)

```
python -B scripts/transcribe_videos.py --videos datasets/veritas_export/videos --out cache/veritas_transcripts.json
```

- Script in tiến độ sau mỗi 100 video, dạng `100/5886`.
- Nếu bị ngắt, chạy lại đúng lệnh trên: script bỏ qua những video đã xong.
- GPU cần khoảng 3–4 GB, nên chạy cùng FedFC được.

Kiểm tra khi xong:

```
python -c "import json; print(len(json.load(open('cache/veritas_transcripts.json', encoding='utf-8'))))"
python -c "import json; from src.data.video_claims import load_veritas; t = json.load(open('cache/veritas_transcripts.json', encoding='utf-8')); s = load_veritas('datasets/veritas_export', t); print({k: len(v) for k, v in s.items()})"
```

- Mong đợi: `5886`, rồi `{'train': 4344, 'dev': 333, 'test': 464}`.
- Sau đó chép `cache/veritas_transcripts.json` về laptop, vào cùng đường dẫn trong repo. Tôi sẽ đo tỉ lệ transcript lặp.

## 5. Kiểm bộ nhớ và tốc độ (P2.1)

```
python -B scripts/profile_llm.py --config configs/llm_video.yaml
```

- Chạy sau bước 4, lúc GPU không chạy việc khác.
- Script chỉ in JSON ra màn hình, không ghi file. Gửi tôi toàn bộ JSON đó.
- Các tiêu chí ở plan, mục S5. Tóm tắt:
  - `peak_reserved_gib` của claim dài nhất dưới 44;
  - bộ nạp dữ liệu nhanh hơn GPU;
  - `train_tokens_per_second` từ 1.000 trở lên.

## 5b. Kiểm code lời giải thích và interpretability (một lần, trước các run)

```
python -B scripts/check_llm.py --config configs/llm_video.yaml
```

- Chạy sau bước 4, lúc GPU không chạy việc khác. Mất khoảng 30 phút (ước tính); phần lớn thời gian là nạp model 11 lần.
- Script chạy code thật trên 4 claim train và 2 claim dev/test mỗi client, rồi tự xoá thư mục tạm trong `outputs/`. Nó chạy:
  - các run 2 round, có và không có cờ;
  - một run zero-shot;
  - IN0, IN1, IN2, IN4;
  - lời giải thích (EG0);
  - tạo target (EG2).
- Script in ra:
  - lời giải thích sinh cho các claim dev;
  - cosine giữa cập nhật của hai client;
  - loss lời giải thích;
  - tóm tắt của IN1, IN2, IN4 và EG2;
  - cuối cùng là 13 dòng `PASS`.
- Mong đợi: cả 13 dòng đều là `PASS`. Nếu có dòng `FAIL` hoặc báo lỗi, gửi tôi toàn bộ output và đừng chạy run 2.

## 5c. Kiểm code của kế hoạch cải thiện (một lần, trước các run; branch `improve-model`)

```
python -B scripts/check_improve.py --config configs/llm_video.yaml
```

- Chạy sau bước 5b, lúc GPU rảnh. Mất khoảng 25 phút (ước tính).
- Script chạy trên vài claim thật mọi tuỳ chọn của `reviews/improvement_plan.md`:
  - PoE, câu hỏi theo client, FedProx, trọng số đều;
  - FFA-LoRA, kể cả chạy tiếp sau khi dừng;
  - rsLoRA, DoRA;
  - hiệu chỉnh;
  - và kiểm 4 cấu hình bị từ chối.
- Mong đợi: 18 dòng `PASS`. Nếu có dòng `FAIL`, gửi tôi toàn bộ output.

## 6. Các run

Chạy lần lượt theo thứ tự trong bảng, mỗi run trong một cửa sổ `tmux`. Thời gian là ước tính trong plan (mục P2.0), chưa đo.

| # | Bước | Thời gian (ước tính) |
|---|---|---|
| 1 | P2.2: zero-shot, model gốc không có LoRA | dưới 1 giờ |
| 2 | P2.4: run chính, FedAvg | tối đa 10 round × 2,4–3,7 giờ |
| 3 | P2.5: xáo video và transcript trên dev | khoảng 1 giờ |
| 4 | P2.6: train tập trung | như run 2 |
| 5 | P2.6: chỉ client TRUE | khoảng 1/3 run 2 |
| 6 | P2.6: chỉ client Veritas | khoảng 2/3 run 2 |
| 7 | P2.7: FedAvg với label DP ε 3 | như run 2 |

Lệnh theo đúng thứ tự trong bảng:

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_zero_shot kind=zero_shot
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_s42 interpretability.update_conflict=true
python -B scripts/perceptual_llm.py --run outputs/llm_fedavg_s42
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_centralized_s42 kind=centralized
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_local_true_s42 kind=local_true
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_local_veritas_s42 kind=local_veritas
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_label_dp_eps3_s42 privacy.label_dp.epsilon=3
```

- Mỗi run in ra thư mục kết quả khi xong, ví dụ `outputs/llm_fedavg_s42`.
- Nếu `outputs/<run_id>` đã tồn tại, lệnh báo lỗi và không ghi đè.
- **Trước run 1:** quyết định 2–3 của plan (loại các claim train trùng với test) vẫn đang mở. Code hiện chưa loại gì. Nếu bạn duyệt, tôi thêm cờ config trước khi bạn chạy.
- **Đổi cấu hình:** thêm `khoá=giá trị` vào cuối lệnh. Ví dụ, muốn dùng phương án A ở P2.0 thì thêm `video.max_frames=8`. Khoá gõ sai thì lệnh báo lỗi ngay.
- **Run 2 có `interpretability.update_conflict=true`:** mỗi round ghi thêm vào `history.json`:
  - cosine giữa cập nhật LoRA của TRUE và của Veritas (bước IN4c);
  - trên branch `improve-model`, thêm `aggregation_gap_*`: sai số khi FedAvg lấy trung bình A và B riêng rẽ (bước I0).
  - Cờ này không làm đổi kết quả train; bước 5b và 5c đã kiểm điều đó.

Xem tiến độ của một run đang chạy (macro-F1 dev trung bình, token/giây, bộ nhớ đỉnh sau mỗi round):

```
python -c "import json; [print(r['round'], round(r['selection_score'], 4), round(r['train_tokens_per_second']), round(r['peak_reserved_gib'], 1)) for r in json.load(open('outputs/llm_fedavg_s42/history.json', encoding='utf-8'))]"
```

Xem kết quả khi run đã xong (macro-F1 dev và test của từng client, và round được chọn):

```
python -c "import json; m = json.load(open('outputs/llm_fedavg_s42/metrics.json', encoding='utf-8')); print({s: {c: round(r['macro_f1'], 4) for c, r in v['clients'].items()} for s, v in m.items()}, m['dev']['selected_round'])"
```

Với run khác, thay `llm_fedavg_s42` trong hai lệnh trên bằng tên run đó.

## 7. Chạy tiếp một run bị dừng giữa chừng

Chạy dòng ứng với run bị dừng:

```
python -B scripts/run_llm.py --resume outputs/llm_zero_shot
python -B scripts/run_llm.py --resume outputs/llm_fedavg_s42
python -B scripts/run_llm.py --resume outputs/llm_centralized_s42
python -B scripts/run_llm.py --resume outputs/llm_local_true_s42
python -B scripts/run_llm.py --resume outputs/llm_local_veritas_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_label_dp_eps3_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_expl_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_poe_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_prompt_s42
python -B scripts/run_llm.py --resume outputs/llm_fedprox_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_uniform_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_ffa_s42
python -B scripts/run_llm.py --resume outputs/llm_fedavg_rslora64_s42
```

- Run chạy tiếp từ round cuối đã lưu, và cho kết quả giống hệt khi chạy liền một mạch.
- `--resume` dùng lại `config_used.yaml` của run, nên không nhận thêm `khoá=giá trị`.
- Run 3 (`perceptual_llm.py`) không có resume: nếu bị dừng, chạy lại đúng lệnh ở bước 6.

## 8. Chép kết quả về laptop

Sau mỗi run, chép thư mục `outputs/<run_id>/` về laptop, vào cùng đường dẫn trong repo. Không cần `adapters/`.

| File | Nội dung |
|---|---|
| `config_used.yaml` | config của run |
| `history.json` | từng round: macro-F1 dev, loss train, token/giây, bộ nhớ đỉnh |
| `metrics_dev.json`, `metrics_test.json`, `metrics.json` | kết quả của round được chọn |
| `scores_dev.json`, `scores_test.json` | logit Yes/No của từng claim |
| `privacy.json` | chỉ có ở run 7 |
| `perceptual_dev.json` | do run 3 ghi vào thư mục `llm_fedavg_s42` |
| `interpret_check_dev.json`, `interpret_ablation_dev.json`, `interpret_occlusion_dev.json`, `interpret_lora_dev.json` | do bước 9 và 10 ghi |
| `explanations_dev.json`, `explanation_metrics_dev.json` (và bản `_test` ở bước 11) | do bước 9, 10, 11 ghi |
| `cache/explanation_targets_all.json`, `cache/explanation_targets_stats.json` | do bước 10 ghi (không nằm trong `outputs/`) |

## 9. Sau run 1–3: interpretability (IN0, IN2, IN1, IN4) và lời giải thích mức sàn (EG1)

Chạy khi run 1 (zero-shot), run 2 (FedAvg) và run 3 (P2.5) đã xong, theo đúng thứ tự. Cả bước mất khoảng 11 giờ (ước tính).

```
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis check
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis check
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis ablation
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis ablation
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis occlusion
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis occlusion
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis lora
python -B scripts/explain_llm.py --run outputs/llm_zero_shot --split dev
python -B scripts/explain_llm.py --run outputs/llm_fedavg_s42 --split dev
```

| Lệnh | Bước | Thời gian (ước tính) | Mong đợi / in ra |
|---|---|---|---|
| `check` | IN0: chấm lại dev, so với `scores_dev.json` | khoảng 10 phút mỗi run | mỗi client có `"mismatched": []`. Nếu không, lệnh dừng với lỗi; gửi tôi output, vì khi đó phân tích không còn tin được |
| `ablation` | IN2: chấm dev khi không có video, khi transcript rỗng, khi chỉ có claim | khoảng 15 phút mỗi run | macro-F1 của từng biến thể |
| `occlusion` | IN1: che từng cặp frame, từng câu transcript, từng từ của claim | khoảng 3 giờ mỗi run | tỉ lệ đóng góp của video, transcript và claim |
| `lora` | IN4: độ lớn LoRA; tắt LoRA theo 12 nhóm | khoảng 1–1,3 giờ | độ lớn theo loại module; mức giảm macro-F1 của từng nhóm |
| `explain_llm.py` | EG1: 3 lời giải thích mỗi claim (input gốc, đổi video, đổi transcript) | khoảng 1,5 giờ mỗi run | tỉ lệ nhất quán, tỉ lệ nhắc nguồn ngoài, ROUGE-L |

- Chép các file mới về laptop như ở bước 8. Tôi sẽ chạy phần phân tích trên laptop (mục 12).

## 10. Sau run 4–7: lời giải thích có train (EG2, EG3)

```
python -B scripts/explanation_targets.py --config configs/llm_video.yaml
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_expl_s42 explanation.weight=0.5 explanation.targets=cache/explanation_targets.json interpretability.update_conflict=true
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_expl_s42 --split dev --analysis check
python -B scripts/explain_llm.py --run outputs/llm_fedavg_expl_s42 --split dev
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_expl_s42 --split dev --analysis occlusion
```

- **Lệnh đầu (EG2)** viết target cho 6.565 claim train. Mất khoảng 6–7 giờ (ước tính).
  - Bị ngắt thì chạy lại đúng lệnh: script bỏ qua claim đã xong.
  - Script in tỉ lệ giữ lại theo client và nhãn. Tiêu chí là từ 0,7 trở lên, và hai nhãn chênh nhau không quá 0,1.
  - Chép `cache/explanation_targets_all.json` và `cache/explanation_targets_stats.json` về laptop để tôi đọc mẫu.
- **Lệnh thứ hai (EG3)** là một run FedAvg có thêm loss lời giải thích, mất như run 2. Bị dừng thì dùng `--resume` như bước 7.
- **Ba lệnh sau** giống bước 9, cho model EG3.

## 11. Cuối cùng: test một lần (EG1, EG3)

Chỉ chạy khi mọi phân tích trên dev đã xong, và tôi đã báo kết quả chọn model:

```
python -B scripts/explain_llm.py --run outputs/llm_fedavg_s42 --split test
python -B scripts/explain_llm.py --run outputs/llm_fedavg_expl_s42 --split test
```

- Mỗi lệnh mất khoảng 2,5 giờ (ước tính; 897 claim test, mỗi claim sinh 3 lần).
- Sau đó tôi chuẩn bị bảng cho người chấm (EG5) từ hai file `explanations_test.json`.

## 12. Phân tích trên laptop (tôi chạy, sau khi bạn chép kết quả về)

```
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py groups --run outputs/llm_fedavg_s42 --split dev
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py faithfulness --run outputs/llm_fedavg_s42 --split dev
```

- `groups` (IN3): macro-F1 theo nền tảng, quý, claim viết lại và ngôn ngữ.
- `faithfulness` (dòng "Trung thực" của EG4): lời giải thích có khớp với kết quả che từng phần của IN1 không.
- Hai lệnh chỉ đọc JSON, không chạy model.

## 13. Hiệu chỉnh hậu kiểm (I1, sau run 1 và run 2)

Trên server, tính margin của input rỗng cho run zero-shot (khoảng 2 phút):

```
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis content_free
```

Chép `outputs/llm_zero_shot/interpret_content_free_dev.json` về laptop. Sau đó tôi chạy trên laptop:

```
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py calibrate --run outputs/llm_zero_shot --split dev
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py calibrate --run outputs/llm_fedavg_s42 --split dev
```

## 14. Khử đường tắt văn phong bằng product-of-experts (I2)

1. **Laptop:** tạo model bias, chỉ đọc claim. Dùng Python gốc vì nó có sklearn; mất khoảng 2 phút:

   ```
   C:/Users/hnguyen/AppData/Local/anaconda3/python -I -B scripts/bias_model.py --config configs/llm_video.yaml
   ```

   Lệnh ghi `cache/bias_probs.json` và in macro-F1 dev của model bias. Lần đo ngày 30/11: TRUE 0,658, Veritas 0,819.
2. Chép `cache/bias_probs.json` lên server, vào cùng đường dẫn trong repo.
3. **Server:** run PoE, rồi các phân tích giống bước 9 cho run này:

   ```
   python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_poe_s42 debias.method=poe debias.bias_probs=cache/bias_probs.json interpretability.update_conflict=true
   python -B scripts/interpret_llm.py --run outputs/llm_fedavg_poe_s42 --split dev --analysis check
   python -B scripts/interpret_llm.py --run outputs/llm_fedavg_poe_s42 --split dev --analysis ablation
   python -B scripts/perceptual_llm.py --run outputs/llm_fedavg_poe_s42
   ```

4. **Laptop:** macro-F1 trên tập ngược bias, cho run chính và cho run PoE:

   ```
   C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py conflict --run outputs/llm_fedavg_s42 --split dev --bias cache/bias_probs.json
   C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py conflict --run outputs/llm_fedavg_poe_s42 --split dev
   ```

## 15. Câu hỏi riêng cho từng client (I3a)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_prompt_s42 prompt.per_client=true interpretability.update_conflict=true
```

## 16. Các bước có điều kiện (I3b, I3c, I4a, I4b)

Chỉ chạy lệnh của bước nào có điều kiện đúng. Tôi sẽ báo điều kiện sau khi đọc kết quả run 2 và P2.6.

| Bước | Điều kiện | Lệnh |
|---|---|---|
| I3b FedProx | cosine giữa hai client ≤ 0 ở đa số round của run 2 | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedprox_s42 fl.algorithm=fedprox interpretability.update_conflict=true` |
| I3c trọng số đều | TRUE trong run 2 kém rõ rệt so với run cục bộ TRUE (run 5) | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_uniform_s42 fl.weighting=uniform interpretability.update_conflict=true` |
| I4a FFA-LoRA | `aggregation_gap_all` ≥ 0,1 ở đa số round của run 2 | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_ffa_s42 lora.freeze_a=true interpretability.update_conflict=true` |
| I4b rsLoRA r 64 | IN4b cho thấy LoRA hiện tại thiếu sức chứa | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_rslora64_s42 lora.rslora=true lora.r=64 interpretability.update_conflict=true` |

- Run nào bị dừng thì chạy tiếp bằng lệnh tương ứng ở bước 7.
