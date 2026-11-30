# Lệnh chạy FedFC-LLM, đầy đủ, theo thứ tự

- **Ngày:** 30/11/2026; cùng ngày thêm đường dẫn server `/home/jovyan/work/FedFC-LLM` (A2, A5). **Code:** branch `improve-model`, chứa mọi phần: train, giải thích, interpretability, cải thiện.
- **Hình minh hoạ** quy trình và các run: artifact "Luồng xử lý FedFC-LLM" (link trong `context_claude/README.md`). Số bước trong hình khớp với file này.
- **Lý do, ước tính và tiêu chí** của từng bước nằm trong các plan:
  - `reviews/llm_video_plan.md` (P2.x);
  - `reviews/explanation_plan.md` (EG, IN);
  - `reviews/improvement_plan.md` (I0–I5).

## Quy ước

- **[S] = server:**
  - Linux, bash, env `fc` (`conda activate fc`);
  - đứng ở thư mục repo `/home/jovyan/work/FedFC-LLM`; đường dẫn tương đối trong lệnh [S] tính từ thư mục này;
  - việc chạy lâu mở trong `tmux` để không dừng khi mất SSH.
- **[L] = laptop:** đứng ở thư mục `C:/Users/hnguyen/Documents/PhD/Code/FedFC-LLM`. Laptop không chạy LLM. Mỗi lệnh [L] ghi rõ interpreter:
  - env `fc` cho các phân tích JSON;
  - Python gốc cho model bias (cần sklearn).
- **Lệnh viết đầy đủ:** không dùng biến shell hay vòng lặp. Lệnh kiểm tra có dòng "Mong đợi"; kết quả khác thì dừng lại và gửi tôi output.
- **Thời gian** là ước tính trong plan, chưa đo. A7 đo tốc độ thật rồi tôi cập nhật.
- **Run:**
  - một seed (42); chọn round trên dev; test chỉ chấm một lần, ở cuối mỗi run;
  - kết quả ghi vào `outputs/<run_id>/`. Thư mục đã tồn tại thì lệnh báo lỗi và không ghi đè;
  - đổi cấu hình bằng `khoá=giá trị` ở cuối lệnh, ví dụ `video.max_frames=8`. Khoá gõ sai thì lệnh báo lỗi ngay.

## A. Chuẩn bị (một lần)

### A1 [L] Đóng gói code

```
git -C C:/Users/hnguyen/Documents/PhD/Code/FedFC-LLM bundle create C:/Users/hnguyen/Documents/PhD/Code/fedfc-llm.bundle --all
```

- Bundle chứa mọi branch và lịch sử, kể cả các file plan và context.
- Chép `C:/Users/hnguyen/Documents/PhD/Code/fedfc-llm.bundle` lên server, vào `/home/jovyan/work/fedfc-llm.bundle` (cạnh thư mục repo, không đặt bên trong).

### A2 [S] Lấy code từ bundle

Thư mục `/home/jovyan/work/FedFC-LLM` đã có `datasets/`, nên không dùng `git clone` được (git không clone vào thư mục không rỗng). Các lệnh sau lấy code vào đúng thư mục đó:

```
cd /home/jovyan/work/FedFC-LLM
git init
git remote add origin /home/jovyan/work/fedfc-llm.bundle
git fetch origin
git checkout improve-model
git log --oneline -1
```

- Mong đợi: dòng cuối là commit mới nhất của `improve-model`.
- `datasets/` nằm trong `.gitignore`, nên git không đụng tới dữ liệu.
- `git checkout improve-model` tạo branch theo dõi `origin/improve-model`, nên `git pull` ở E3 chạy được.
- Nếu `/home/jovyan/work/FedFC-LLM/.git` đã có từ trước, bỏ qua A2 và gửi tôi output của `git -C /home/jovyan/work/FedFC-LLM log --oneline -1`.

### A3 [S] Cài thêm gói vào env `fc`

```
python -m pip install av==19.0.2
python -m pip install peft==0.22.0 --no-deps
python -c "import av, peft, torch, transformers; print(av.__version__, peft.__version__, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
```

- Mong đợi: `19.0.2 0.22.0 2.12.0+cu126 5.17.0 NVIDIA RTX A6000`.
- `--no-deps` giữ nguyên torch và transformers mà FedFC đang dùng.

### A4 [S] Tải model

```
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', revision='cc594898137f460bfe9f0759e9844b3ce807cfb5'))"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('openai/whisper-large-v3-turbo'))"
python -c "from transformers import AutoProcessor; p = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct', revision='cc594898137f460bfe9f0759e9844b3ce807cfb5', local_files_only=True); print(p.tokenizer.encode('Yes', add_special_tokens=False), p.tokenizer.encode('No', add_special_tokens=False))"
```

- Qwen khoảng 16,6 GB, Whisper khoảng 1,6 GB.
- Mong đợi ở lệnh cuối: `[9454] [2753]`.

### A5 [S] Kiểm dữ liệu

Dữ liệu đã chép vào `/home/jovyan/work/FedFC-LLM/datasets` (30/11).

```
ls /home/jovyan/work/FedFC-LLM/datasets /home/jovyan/work/FedFC-LLM/datasets/TRUE_Dataset /home/jovyan/work/FedFC-LLM/datasets/veritas
```

- Mong đợi:
  - `datasets`: `TRUE_Dataset  veritas`;
  - `TRUE_Dataset`: `test  test_output  test_set.txt  test_video  train_val  train_val_output  train_val_set.txt  train_val_video`;
  - `veritas`: `claims.json  images  media.json  readme.txt  videos`.
- Config dùng `datasets/TRUE_Dataset` và `datasets/veritas`, giống tên trên server; trên laptop cũng dùng đúng hai tên này. Thấy tên khác, hoặc thư mục lồng nhau, thì gửi tôi output của `ls`.

```
python -c "from src.data.video_claims import load_true; s = load_true('datasets/TRUE_Dataset'); print({k: len(v) for k, v in s.items()}, sum(len(r.videos) for v in s.values() for r in v))"
```

- Mong đợi: `{'train': 2243, 'dev': 249, 'test': 433} 2925`.
- Đây là số của loader. Khi train và chấm, `data.drop_test_duplicates: true` loại 21 claim train và 2 claim dev của TRUE, cùng 1 claim train của Veritas, vì trùng claim test hoặc dùng chung video với test. Các run dùng TRUE 2.222 / 247 / 433 và Veritas 4.343 / 333 / 464.

### A6 [S] Chép lời video Veritas (Whisper)

```
python -B scripts/transcribe_videos.py --videos datasets/veritas/videos --out cache/veritas_transcripts.json
python -c "import json; print(len(json.load(open('cache/veritas_transcripts.json', encoding='utf-8'))))"
python -c "import json; from src.data.video_claims import load_veritas; t = json.load(open('cache/veritas_transcripts.json', encoding='utf-8')); s = load_veritas('datasets/veritas', t); print({k: len(v) for k, v in s.items()})"
```

- Lệnh đầu chạy trong `tmux`. Bị ngắt thì chạy lại đúng lệnh: script bỏ qua video đã xong. GPU cần khoảng 3–4 GB, nên chạy cùng FedFC được.
- Mong đợi: `5886`, rồi `{'train': 4344, 'dev': 333, 'test': 464}`.
- Chép `cache/veritas_transcripts.json` về laptop, vào cùng đường dẫn. Tôi kiểm tỉ lệ transcript lặp.

### A7 [S] Đo bộ nhớ và tốc độ (P2.1)

```
python -B scripts/profile_llm.py --config configs/llm_video.yaml
```

- Chạy lúc GPU không chạy việc khác. Script chỉ in JSON; gửi tôi toàn bộ.
- Tiêu chí:
  - `peak_reserved_gib` của claim dài nhất dưới 44;
  - bộ nạp dữ liệu nhanh hơn GPU;
  - `train_tokens_per_second` từ 1.000 trở lên. Nếu không, chuyển sang lấy 8 frame (`video.max_frames=8`).

### A8 [S] Kiểm code giải thích và interpretability

```
python -B scripts/check_llm.py --config configs/llm_video.yaml
```

- Khoảng 30 phút. Mong đợi: 13 dòng `PASS`.

### A9 [S] Kiểm code của kế hoạch cải thiện

```
python -B scripts/check_improve.py --config configs/llm_video.yaml
```

- Khoảng 25 phút. Mong đợi: 18 dòng `PASS`.
- Có dòng `FAIL` ở A8 hay A9 thì gửi tôi output và đừng chạy phần B.

### A10 [L] Model bias chỉ đọc claim (cho C5)

```
C:/Users/hnguyen/AppData/Local/anaconda3/python -I -B scripts/bias_model.py --config configs/llm_video.yaml
```

- Ghi `cache/bias_probs.json`. Mong đợi: macro-F1 dev TRUE 0,658, Veritas 0,819 (đo ngày 30/11).
- Chép `cache/bias_probs.json` lên server, vào `/home/jovyan/work/FedFC-LLM/cache/bias_probs.json`.

## B. Run chính và phân tích

### B1 [S] Run 1: zero-shot (P2.2)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_zero_shot kind=zero_shot
```

- Dưới 1 giờ; chỉ chấm dev và test.

### B2 [S] Run 2: FedAvg, run chính (P2.4)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_s42 interpretability.update_conflict=true
```

- Tối đa 10 round × 2,4–3,7 giờ.
- Cờ `update_conflict` ghi thêm vào `history.json` cosine giữa cập nhật của hai client (IN4c) và sai số tổng hợp (I0). Cờ không làm đổi kết quả train.

### B3 [S] Xáo video và transcript (P2.5)

```
python -B scripts/perceptual_llm.py --run outputs/llm_fedavg_s42
```

- Khoảng 1 giờ (11 lượt chấm dev).

### B4 [S] Kiểm chấm lại (IN0)

```
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis check
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis check
```

- Khoảng 10 phút mỗi lệnh. Mong đợi: mỗi client có `"mismatched": []`. Nếu không, lệnh dừng với lỗi; gửi tôi output.

### B5 [S] Bỏ hẳn từng loại input (IN2)

```
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis ablation
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis ablation
```

- Khoảng 15 phút mỗi lệnh.

### B6 [S] Che từng phần input (IN1)

```
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis occlusion
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis occlusion
```

- Khoảng 3 giờ mỗi lệnh.

### B7 [S] LoRA học ở đâu (IN4a–b)

```
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_s42 --split dev --analysis lora
```

- Khoảng 1–1,3 giờ.

### B8 [S] Margin của input rỗng (I1)

```
python -B scripts/interpret_llm.py --run outputs/llm_zero_shot --split dev --analysis content_free
```

- Khoảng 2 phút.

### B9 [S] Lời giải thích mức sàn (EG1)

```
python -B scripts/explain_llm.py --run outputs/llm_zero_shot --split dev
python -B scripts/explain_llm.py --run outputs/llm_fedavg_s42 --split dev
```

- Khoảng 1,5 giờ mỗi lệnh.

### B10 [L] Phân tích trên laptop (tôi chạy, sau khi bạn chép kết quả B1–B9 về)

```
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py groups --run outputs/llm_fedavg_s42 --split dev
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py faithfulness --run outputs/llm_fedavg_s42 --split dev
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py calibrate --run outputs/llm_zero_shot --split dev
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py calibrate --run outputs/llm_fedavg_s42 --split dev
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py conflict --run outputs/llm_fedavg_s42 --split dev --bias cache/bias_probs.json
```

- Năm lệnh này lần lượt tính:
  - IN3: kết quả theo nhóm;
  - EG4: dòng "trung thực";
  - I1: hiệu chỉnh cho zero-shot và cho FedAvg;
  - I2: macro-F1 trên tập ngược bias.
- Chỉ đọc JSON, không chạy model.
- Sau bước này, tôi báo C5 và các dòng của C7 có chạy không. Riêng I3c còn chờ C1.

## C. So sánh, privacy, lời giải thích có train, cải thiện

### C1 [S] Run 4–6: train tập trung và train cục bộ (P2.6)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_centralized_s42 kind=centralized
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_local_true_s42 kind=local_true
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_local_veritas_s42 kind=local_veritas
```

- Thời gian lần lượt: như run 2, khoảng 1/3 run 2, khoảng 2/3 run 2.

### C2 [S] Run 7: label DP ε 3 (P2.7)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_label_dp_eps3_s42 privacy.label_dp.epsilon=3
```

- Như run 2.

### C3 [S] Target lời giải thích (EG2)

```
python -B scripts/explanation_targets.py --config configs/llm_video.yaml
```

- Khoảng 6–7 giờ. Bị ngắt thì chạy lại đúng lệnh: script bỏ qua claim đã xong.
- Mong đợi:
  - tỉ lệ giữ lại từ 0,7 trở lên ở mỗi client và mỗi nhãn;
  - tỉ lệ của hai nhãn chênh nhau không quá 0,1.
- Chép `cache/explanation_targets_all.json` và `cache/explanation_targets_stats.json` về laptop để tôi đọc mẫu.

### C4 [S] Run có lời giải thích (EG3) và đánh giá (EG4)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_expl_s42 explanation.weight=0.5 explanation.targets=cache/explanation_targets.json interpretability.update_conflict=true
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_expl_s42 --split dev --analysis check
python -B scripts/explain_llm.py --run outputs/llm_fedavg_expl_s42 --split dev
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_expl_s42 --split dev --analysis occlusion
```

- Run như run 2, thêm khoảng 5%. Ba lệnh sau tốn khoảng 10 phút, 1,5 giờ và 3 giờ.

### C5 [S] Khử đường tắt văn phong bằng product-of-experts (I2)

Cần `cache/bias_probs.json` từ A10. Chỉ chạy khi B3 (P2.5) và B5 (IN2) cho thấy model dựa vào văn phong claim; tôi báo sau B10.

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_poe_s42 debias.method=poe debias.bias_probs=cache/bias_probs.json interpretability.update_conflict=true
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_poe_s42 --split dev --analysis check
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_poe_s42 --split dev --analysis ablation
python -B scripts/perceptual_llm.py --run outputs/llm_fedavg_poe_s42
```

[L] Sau khi chép kết quả về:

```
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py conflict --run outputs/llm_fedavg_poe_s42 --split dev
```

### C6 [S] Câu hỏi riêng cho từng client (I3a)

```
python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_prompt_s42 prompt.per_client=true interpretability.update_conflict=true
python -B scripts/interpret_llm.py --run outputs/llm_fedavg_prompt_s42 --split dev --analysis check
```

### C7 [S] Các run có điều kiện (I3b, I3c, I4a, I4b)

Chỉ chạy dòng nào có điều kiện đúng; tôi báo điều kiện sau B10 và C1.

| Bước | Điều kiện | Lệnh |
|---|---|---|
| I3b FedProx | cosine giữa hai client ≤ 0 ở đa số round của run 2 | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedprox_s42 fl.algorithm=fedprox interpretability.update_conflict=true` |
| I3c trọng số đều | TRUE trong run 2 kém rõ rệt so với run cục bộ TRUE | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_uniform_s42 fl.weighting=uniform interpretability.update_conflict=true` |
| I4a FFA-LoRA | `aggregation_gap_all` ≥ 0,1 ở đa số round của run 2 | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_ffa_s42 lora.freeze_a=true interpretability.update_conflict=true` |
| I4b rsLoRA r 64 | IN4b cho thấy LoRA thiếu sức chứa | `python -B scripts/run_llm.py --config configs/llm_video.yaml run_id=llm_fedavg_rslora64_s42 lora.rslora=true lora.r=64 interpretability.update_conflict=true` |

## D. Cuối cùng: test một lần

Chỉ chạy khi mọi so sánh trên dev đã xong và tôi đã báo cấu hình được chọn. Mỗi run train đã tự chấm test một lần ở cuối (`metrics_test.json`); phần dưới chỉ thêm lời giải thích và các phân tích test.

### D1 [S] Lời giải thích trên test (EG1, EG3)

```
python -B scripts/explain_llm.py --run outputs/llm_fedavg_s42 --split test
python -B scripts/explain_llm.py --run outputs/llm_fedavg_expl_s42 --split test
```

- Khoảng 2,5 giờ mỗi lệnh.

### D2 [L] Phân tích test (tôi chạy)

```
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py conflict --run outputs/llm_fedavg_s42 --split test --bias cache/bias_probs.json
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py conflict --run outputs/llm_fedavg_poe_s42 --split test
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py groups --run outputs/llm_fedavg_s42 --split test
```

Chỉ khi B10 cho thấy hiệu chỉnh (I1) tăng macro-F1 dev trung bình từ 0,02 trở lên; độ dịch vẫn lấy từ train và dev:

```
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py calibrate --run outputs/llm_zero_shot --split test
C:/Users/hnguyen/AppData/Local/anaconda3/envs/fc/python -B scripts/analyze_llm.py calibrate --run outputs/llm_fedavg_s42 --split test
```

- **EG5 (người chấm):** tôi chuẩn bị bảng chấm mù từ hai file `explanations_test.json`. Code cho bảng này chưa viết.

## E. Chạy tiếp và xem kết quả

### E1 [S] Chạy tiếp một run bị dừng

Chạy dòng ứng với run bị dừng. Run chạy tiếp từ round cuối đã lưu, và cho kết quả giống hệt khi chạy liền một mạch.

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

- `--resume` dùng lại `config_used.yaml` của run, nên không nhận thêm `khoá=giá trị`.
- Các lệnh phân tích (`perceptual_llm.py`, `interpret_llm.py`, `explain_llm.py`) không có resume. Bị dừng thì chạy lại đúng lệnh. Riêng `explanation_targets.py` tự bỏ qua claim đã xong.

### E2 [S] Xem tiến độ và kết quả của run 2

Mỗi round: macro-F1 dev trung bình, token/giây, bộ nhớ đỉnh, cosine giữa hai client, sai số tổng hợp:

```
python -c "import json; [print(r['round'], round(r['selection_score'], 4), round(r['train_tokens_per_second']), round(r['peak_reserved_gib'], 1), round(r['update_cosine_all'], 3), round(r['aggregation_gap_all'], 3)) for r in json.load(open('outputs/llm_fedavg_s42/history.json', encoding='utf-8'))]"
```

Khi run xong: macro-F1 dev và test của từng client, và round được chọn:

```
python -c "import json; m = json.load(open('outputs/llm_fedavg_s42/metrics.json', encoding='utf-8')); print({s: {c: round(r['macro_f1'], 4) for c, r in v['clients'].items()} for s, v in m.items()}, m['dev']['selected_round'])"
```

- Với run khác, thay `llm_fedavg_s42` bằng tên run đó.
- Lệnh tiến độ in hai giá trị cuối chỉ khi run có `interpretability.update_conflict=true` và train hai client. Với run khác, bỏ hai giá trị đó khỏi lệnh. Run zero-shot không có `history.json`.

### E3 [L] rồi [S] Cập nhật code trên server

Khi tôi báo có commit mới. Trên laptop, tạo lại bundle bằng đúng lệnh A1, rồi chép đè lên `/home/jovyan/work/fedfc-llm.bundle` trên server. Trên server:

```
cd /home/jovyan/work/FedFC-LLM
git pull
git log --oneline -1
```

- Mong đợi: dòng cuối là commit tôi báo.

## F. Chép kết quả về laptop

Sau mỗi bước [S], chép thư mục `/home/jovyan/work/FedFC-LLM/outputs/<tên run>/` về laptop, vào `C:/Users/hnguyen/Documents/PhD/Code/FedFC-LLM/outputs/<tên run>/`. Không cần `adapters/`.

| File | Do bước | Nội dung |
|---|---|---|
| `config_used.yaml`, `history.json` | mọi run train | config; từng round: macro-F1 dev, loss, token/giây, bộ nhớ, cosine, sai số tổng hợp |
| `metrics_dev.json`, `metrics_test.json`, `metrics.json` | mọi run | kết quả ở round được chọn |
| `scores_dev.json`, `scores_test.json` | mọi run | logit Yes/No của từng claim |
| `privacy.json` | C2 | thông tin label DP |
| `perceptual_dev.json` | B3, C5 | P2.5 |
| `interpret_check_dev.json`, `interpret_ablation_dev.json`, `interpret_occlusion_dev.json`, `interpret_lora_dev.json`, `interpret_content_free_dev.json` | B4–B8, C4–C6 | IN0, IN2, IN1, IN4, I1 |
| `explanations_dev.json`, `explanation_metrics_dev.json` (và bản `_test`) | B9, C4, D1 | EG1, EG4 |
| `cache/veritas_transcripts.json` | A6 | transcript Veritas |
| `cache/explanation_targets_all.json`, `cache/explanation_targets_stats.json` | C3 | target EG2 và tỉ lệ giữ lại |
