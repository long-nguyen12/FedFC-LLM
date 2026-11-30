# FedFC-LLM: kế hoạch cải thiện model, dựa trên các nghiên cứu về fine-tune LLM theo kiểu federated

- **Ngày:** 30/11/2026.
- **Trạng thái:** bạn duyệt ngày 30/11. Code nằm trên branch `improve-model` (commit `ef5dd10`); lệnh chạy ở `reviews/runs.md`: kiểm ở A9; I0 ở B2; I1 ở B8 và B10; I2 ở A10, B10 và C5; I3a ở C6; I3b, I3c, I4a, I4b ở C7.

  | Bước | Code | Kiểm trên laptop (không chạy LLM) |
  |---|---|---|
  | I0 | `update_conflict` ghi `aggregation_gap_*`, cùng cờ `interpretability.update_conflict` | khớp cách tính trực tiếp (0,4101 cả hai cách); bằng 0 khi A dùng chung |
  | I1 | `interpret_llm.py --analysis content_free`; `analyze_llm.py calibrate` | độ dịch đúng: log(824/1.398) = −0,5286 với TRUE |
  | I2 | `scripts/bias_model.py` (Python gốc, sklearn); `debias.method: poe`; `analyze_llm.py conflict` | model bias chạy trên toàn bộ dữ liệu (xem I2); đếm đúng 80 claim ngược bias ở TRUE |
  | I3a | `prompt.per_client` | câu hỏi mặc định không đổi; câu hỏi riêng cho từng client đúng |
  | I3b, I3c | `fl.algorithm: fedprox`, `fl.prox_mu`; `fl.weighting: uniform` | kiểm tĩnh |
  | I4a, I4b | `lora.freeze_a` (A đóng băng được lưu một lần, nạp lại khi chạy tiếp và khi phân tích); `lora.rslora`, `lora.dora` | hệ số rsLoRA đúng (32/√16 = 8) |

  - Bước kiểm trên server, `scripts/check_improve.py` (18 dòng `PASS`), chưa chạy.
  - Config không có các khoá mới thì giữ đúng hành vi cũ.
  - Hai cấu hình bị từ chối:
    - PoE cùng label DP, vì model bias thấy nhãn thật;
    - PoE cùng target lời giải thích.
  - **Giới hạn khi dùng DoRA:** cosine, sai số tổng hợp và độ lớn ở IN4 chỉ tính phần B·A, không tính vector độ lớn. Tắt toàn bộ LoRA cũng không đưa model về đúng zero-shot.
- **Model hiện tại:**
  - Qwen2.5-VL-7B frozen, LoRA r 16 trên 7 lớp tuyến tính của phần LLM;
  - FedAvg giữa client TRUE và client Veritas, trọng số theo số claim;
  - mỗi claim gồm 16 frame, transcript và claim; đáp án là logit `Yes`/`No` ở token đầu;
  - có thêm run label DP ε 3 và phần giải thích (`reviews/explanation_plan.md`).
- **Ràng buộc giữ nguyên:**
  - một seed (42); chênh lệch 0,01–0,02 coi là chưa kết luận được;
  - chọn trên dev, test chỉ chấm một lần;
  - chỉ dùng FedAvg, FedProx, FedAdam (phạm vi đã chốt từ FedFC);
  - không đề xuất DP-SGD mức record khi chưa hỏi bạn;
  - retrieval cho Veritas chưa quyết;
  - không chạy LLM trên laptop.

## 1. Các nghiên cứu đã đọc

| Nhóm | Công trình | Ý chính | Liên quan tới repo |
|---|---|---|---|
| Khung và benchmark | OpenFedLLM (Ye và cs., KDD 2024) | Gói 7 thuật toán FL cho instruction tuning. Mọi thuật toán FL đều hơn train cục bộ, nhưng không có thuật toán nào luôn thắng: SCAFFOLD, FedAvgM, FedAdagrad tốt ở miền tài chính, còn ở miền y tế FedAvg, FedProx, FedAdagrad tốt nhất về trung bình | không có lý do mặc định để bỏ FedAvg; chỉ thử FedProx/FedAdam khi có dấu hiệu hai client xung đột (I3) |
| Khung và benchmark | Hai survey năm 2025 (arXiv 2503.12016, 2504.21099) | Phân loại PEFT trong FL: LoRA, prompt, adapter | bối cảnh chung |
| Sai số khi tổng hợp LoRA | FFA-LoRA (Sun và cs., ICLR 2024) | Đóng băng A ngẫu nhiên, chỉ train và tổng hợp B. Tổng hợp trở nên chính xác, chỉ gửi đi một nửa số tham số, và ổn định hơn khi có DP | ứng viên I4a, vẫn là FedAvg |
| Sai số khi tổng hợp LoRA | FLASC (arXiv 2406.05233) | Kiểm lại: FFA-LoRA không hơn LoRA, cả khi có lẫn không có DP | bằng chứng trái chiều, nên phải đo trước (I0) |
| Sai số khi tổng hợp LoRA | FLoRA (Wang và cs., NeurIPS 2024); FedEx-LoRA (Singhal và cs., ACL 2025); LoRA-FAIR (Bian và cs., ICCV 2025); FRLoRA (Yan và cs., ICLR 2025) | Tổng hợp chính xác bằng cách xếp chồng (FLoRA), cộng phần dư vào weight gốc (FedEx-LoRA), hiệu chỉnh B ở server (LoRA-FAIR), hoặc cộng phần dư và khởi tạo lại (FRLoRA) | là thuật toán tổng hợp mới, ngoài phạm vi đã chốt (I5) |
| Lệch giữa client, cá nhân hoá | FedSA-LoRA (Guo và cs., ICLR 2025) | A mang kiến thức chung, B mang kiến thức riêng của client; chỉ chia sẻ A | ngoài phạm vi (I5) |
| Lệch giữa client, cá nhân hoá | FedDPA (NeurIPS 2024); HetLoRA (Cho và cs., EMNLP 2024) | Adapter toàn cục cộng adapter cục bộ (FedDPA); rank khác nhau theo client (HetLoRA) | ngoài phạm vi (I5) |
| FL cho MLLM | FedMLLM (Xu và cs., arXiv 2411.14717) | Benchmark fine-tune MLLM bằng LoRA theo kiểu federated khi các client lệch về phương thức. Prompt tốt hơn và regularization là hai cách đơn giản mà hiệu quả | ủng hộ I3a (câu hỏi theo client) |
| FL cho MLLM | FediLoRA (arXiv 2509.06984) | Fine-tune federated khi một số client thiếu phương thức | tham khảo |
| FL cho MLLM | Kết quả tìm kiếm | Không tìm thấy công trình nào fine-tune LLM cho video theo kiểu federated | đây là khoảng trống mà repo lấp |
| MLLM phát hiện tin sai | SNIFFER (Qi và cs., CVPR 2024) | Instruction tuning hai giai đoạn cho MLLM; phát hiện ảnh dùng sai bối cảnh kèm lời giải thích | ủng hộ hướng EG (train kèm lời giải thích) |
| MLLM phát hiện tin sai | FakeSV-VLM (arXiv 2508.19639); VMID (arXiv 2411.10032) | VLM hoặc LLM cho tin giả dạng video ngắn (FakeSV); adapter mixture-of-experts | đối chiếu kết quả |
| Đường tắt trong dữ liệu | Schuster và cs. (EMNLP 2019) | Ở FEVER, model chỉ đọc claim gần bằng model có evidence. Khi bỏ các tín hiệu đó, model tụt mạnh | đúng hiện tượng probe 0,777 của Veritas |
| Đường tắt trong dữ liệu | Clark và cs. (EMNLP 2019); Utama và cs. (EMNLP 2020) | Train một model chỉ học bias, rồi train model chính trong một ensemble với nó (product-of-experts). Utama làm được cả khi chưa biết bias là gì | I2 |
| Hiệu chỉnh và lệch lớp | Zhao và cs. (ICML 2021) | LLM lệch về một đáp án. Đo độ lệch bằng một input rỗng (content-free) rồi trừ đi | I1a (zero-shot) |
| Hiệu chỉnh và lệch lớp | Menon và cs. (ICLR 2021) | Điều chỉnh logit theo tần suất nhãn; Fisher-consistent cho balanced error | I1b; FedFC đã dùng (A6) |
| Biến thể LoRA | DoRA (Liu và cs., ICML 2024); rsLoRA (arXiv 2312.03732) | DoRA tách độ lớn và hướng, hơn LoRA cả ở LLaVA. rsLoRA đổi hệ số α/r thành α/√r để rank cao vẫn học tốt | I4b |

## 2. Bài học cho repo này

1. **Đo sai số tổng hợp trước khi sửa.** FedAvg trên LoRA không chính xác về mặt toán học. Nhưng bằng chứng về các cách sửa còn trái chiều, và các cách sửa mạnh nhất nằm ngoài phạm vi đã chốt. Với 2 client và 1 epoch mỗi round, sai số này có thể nhỏ.
2. **Chỉ đổi thuật toán khi có bằng chứng.** Không có thuật toán FL nào luôn thắng. FedProx và FedAdam (trong phạm vi) chỉ đáng thử khi IN4c cho thấy cập nhật của hai client ngược hướng.
3. **Hai client hỏi hai việc khác nhau.** TRUE hỏi claim có đúng không (rating Snopes). Veritas hỏi claim có mô tả trung thực video không (integrity). FedMLLM cho thấy prompt phù hợp là cách rẻ để giảm lệch.
4. **Điểm yếu lớn nhất là đường tắt văn phong.** Probe chỉ đọc claim đạt 0,777 ở Veritas, và 2.010/2.016 nhãn Intact là claim do LLM viết lại. Đây đúng là loại bias mà product-of-experts được thiết kế để xử lý.
5. **Lệch nhãn có thể sửa gần như miễn phí.** Đọc logit `Yes`/`No` dễ lệch về một đáp án, và REFUTE chiếm khoảng 62–64%. Hiệu chỉnh hậu kiểm không cần train thêm.

## 3. Các bước cải thiện (theo thứ tự ưu tiên)

### I0. Đo sai số tổng hợp của FedAvg trên LoRA (chẩn đoán)

- **Lý do:** bài học 1. Đo trên chính run chính, rồi mới quyết có cần FFA-LoRA hay các cách tổng hợp khác không.
- **Sửa:**
  - Mở rộng IN4c, cùng cờ `interpretability.update_conflict`. Mỗi round ghi `aggregation_gap` = ‖Σₖ wₖBₖAₖ − B̄Ā‖ / ‖Σₖ wₖBₖAₖ − B₀A₀‖, với B̄ và Ā là trung bình có trọng số của B và A. Ghi theo loại module và cho toàn bộ.
  - Tính bằng `lora_inner`, giống IN4c, nên không phải dựng ΔW.
  - Muốn có số này từ run chính thì phải code trước khi chạy P2.4.
- **Kiểm chứng:**
  - laptop: trên tensor ngẫu nhiên, công thức phải khớp cách tính trực tiếp;
  - server: `check_llm.py`, bật cờ phải không làm đổi adapter.
- **Tiêu chí đạt:** chỉ báo cáo. Quy tắc quyết định đề xuất: nếu gap từ 10% trở lên ở đa số round thì làm I4a; nếu dưới 10% thì bỏ hướng sửa cách tổng hợp.

### I1. Hiệu chỉnh hậu kiểm (không train thêm)

- **Lý do:** bài học 5.
- **Sửa:**
  - **(a) Zero-shot (P2.2), contextual calibration theo Zhao 2021:**
    - đo margin m = logit(`Yes`) − logit(`No`) của một input rỗng: claim "N/A", không video, transcript "(none)";
    - trừ margin đó khỏi margin của từng claim.
    - Cần một lượt forward trên server: thêm phân tích `content_free` vào `interpret_llm.py`.
  - **(b) Model đã train, logit adjustment hậu kiểm theo Menon 2021:**
    - margin − τ·log(π_SUPPORT / π_REFUTE), với π là phân bố nhãn train của chính client đó, τ = 1 cố định, không tune;
    - tính trên laptop từ `scores_*.json` (thêm `analyze_llm.py calibrate`).
- **Kiểm chứng:** macro-F1 dev của từng client, trước và sau khi hiệu chỉnh.
- **Tiêu chí đạt:** chỉ dùng bản hiệu chỉnh cho kết quả chính nếu nó tăng macro-F1 dev trung bình từ 0,02 trở lên. Lựa chọn chốt trên dev; test chấm một lần.
- **Chi phí:** dưới 0,1 giờ GPU.

### I2. Khử đường tắt văn phong của claim bằng product-of-experts (cải thiện chính)

- **Lý do:** bài học 4, và đây cũng là điểm mà phần interpretability sẽ đo (IN2 `claim_only`, P2.5). Nếu IN2 cho thấy model chỉ đọc claim đã gần bằng khi đủ input, I2 là cách sửa trực tiếp.
- **Model bias, đo ngày 30/11** trên split đã loại bản trùng (`bias_model.py`):

  | Client | Macro-F1 trên train (5-fold) | Macro-F1 trên dev | Claim dev ngược bias |
  |---|---:|---:|---:|
  | TRUE | 0,624 | 0,658 | 80 / 247 (32%) |
  | Veritas | 0,819 | 0,819 | 57 / 333 (17%) |

  - Chỉ đọc văn phong claim đã đạt 0,819 trên dev Veritas. VLM phải vượt con số này mới cho thấy nó dùng thêm video hoặc transcript.
  - Tập ngược bias của Veritas chỉ có 57 claim, nên macro-F1 trên tập này dao động mạnh. Kết luận của I2 phải dựa thêm vào IN2 và P2.5, không chỉ dựa vào tập này.
- **Sửa:**
  - **Model bias, tại mỗi client:** model chỉ đọc claim (TF-IDF ký tự 2–5 cộng hồi quy logistic, giống probe đã đo), train trên train của client đó.
    - Xác suất cho chính các claim train lấy theo kiểu 5-fold: mỗi claim được chấm bởi model không thấy nó lúc train. Nếu không, model bias thuộc lòng nhãn train.
    - Model bias không rời client.
  - **Loss khi train VLM:** cross-entropy của (z + log p_bias), với z là 2 logit [`No`, `Yes`]. Khi chấm chỉ dùng z.
    - Claim nào model bias đã đoán đúng thì gần như không đẩy gradient vào VLM. VLM phải học từ phần còn lại: video và transcript.
  - **Config:** cờ `debias.method` (mặc định `none`) và `debias.bias_probs` (đường dẫn file xác suất).
  - **Xác suất bias tính trên laptop** bằng sklearn của Python gốc (không chạy LLM, không thêm thư viện vào env `fc`), rồi chép lên server.
  - **Run:** `llm_fedavg_poe_s42`.
- **Kiểm chứng:**
  - macro-F1 dev toàn bộ;
  - macro-F1 dev trên **tập ngược bias**, tức các claim dev mà model chỉ đọc claim đoán sai;
  - IN2 `claim_only`; P2.5 P(video).
- **Tiêu chí đạt:**
  - macro-F1 trên tập ngược bias tăng từ 0,05 trở lên so với P2.4;
  - macro-F1 dev toàn bộ không giảm quá 0,02;
  - P(video) tăng.
- **Chi phí:** một run, như P2.4 (24–37 giờ, ước tính); model bias mất vài phút CPU.

### I3. Hai client hỏi hai việc khác nhau

- **Lý do:** bài học 2 và 3.
- **Sửa:**
  - **(a) Câu hỏi theo client.**
    - TRUE: "Is the claim true? Answer Yes or No."
    - Veritas: "Does the claim accurately describe the video? Answer Yes or No."
    - `Yes`/`No` vẫn là 1 token. Cờ `prompt.per_client`, mặc định `false`.
  - **(b) FedProx** (μ = 0,01 cố định, trong phạm vi đã chốt): chỉ làm khi IN4c cho cosine giữa cập nhật hai client ≤ 0 ở đa số round.
  - **(c) Trọng số FedAvg đều (0,5 / 0,5)** thay vì theo số claim: chỉ làm khi TRUE, client nhỏ hơn, kém rõ rệt so với run cục bộ của chính nó (P2.6).
- **Kiểm chứng:** macro-F1 dev của từng client và của client kém nhất; cosine IN4c.
- **Tiêu chí đạt:** client kém nhất tăng từ 0,02 trở lên, và trung bình hai client không giảm.
- **Chi phí:** mỗi biến thể là một run.

### I4. Cấu trúc LoRA, vẫn tổng hợp bằng FedAvg

- **(a) FFA-LoRA:** đóng băng A, chỉ train và tổng hợp B.
  - Chỉ làm khi I0 cho sai số lớn.
  - Tổng hợp thành chính xác, và chỉ còn gửi B: 22.249.472 trên 40.370.176 tham số (55%), khoảng 89 MB fp32 mỗi chiều thay vì 161,5 MB.
  - Có bằng chứng trái chiều (FLASC), nên đây là thí nghiệm, không thành mặc định.
- **(b) rsLoRA với r 64**, hoặc DoRA.
  - Chỉ làm khi IN4b cho thấy LoRA hiện tại có vẻ thiếu sức chứa, ví dụ khối layer nào tắt đi cũng làm tụt nhiều.
  - DoRA chậm hơn LoRA, nên để sau rsLoRA.
- **Kiểm chứng:** macro-F1 dev; dung lượng gửi đi mỗi round.
- **Tiêu chí đạt:** macro-F1 dev trung bình tăng từ 0,02 trở lên.
- **Chi phí:** mỗi biến thể là một run.

### I5. Cần bạn quyết, vì thay đổi thiết kế hoặc phạm vi

1. **LoRA cho merger hoặc vision tower** (hiện frozen). Có thể giúp đọc chữ trên màn hình; DoRA cho thấy lợi ích ở VLM.
2. **Retrieval:** lấy bằng chứng từ web cho Veritas, đúng thiết lập gốc của bộ này. Hiện ghi là "chưa quyết, hỏi trước".
3. **Thuật toán ngoài FedAvg/FedProx/FedAdam:** tổng hợp chính xác (FedEx-LoRA, FLoRA, LoRA-FAIR, FRLoRA) và cá nhân hoá (FedSA-LoRA, FedDPA). Chỉ làm nếu bạn mở lại phạm vi đã chốt.

## 4. Thứ tự và chi phí

| # | Bước | Khi nào | GPU (ước tính) |
|---|---|---|---|
| 1 | I0 | code trước P2.4; số liệu có ngay trong run chính | không đáng kể |
| 2 | I1 | sau P2.2 và P2.4 | dưới 0,1 giờ |
| 3 | I2 | sau khi IN2 và P2.5 xác nhận có đường tắt | một run (24–37 giờ) |
| 4 | I3a | sau I2 | một run |
| 5 | I3b, I3c, I4a, I4b | chỉ khi điều kiện của từng bước đúng | mỗi bước một run |
| – | Test | một lần, cho cấu hình đã chốt trên dev | như các run |

Nếu làm đủ I2, I3a và hai bước có điều kiện thì thêm khoảng 4 run, tức 100–150 giờ GPU (ước tính), chưa tính các seed khác.

## 5. Quyết định cần bạn

| # | Quyết định | Đề xuất |
|---|---|---|
| 1 | Làm I0 (phải code trước P2.4) | có |
| 2 | Làm I1, I2, I3a theo thứ tự trên | có |
| 3 | Ngưỡng cho các bước có điều kiện: gap 10% cho I4a; cosine ≤ 0 cho I3b | như trên |
| 4 | I5 | giữ ngoài phạm vi, cho tới khi có kết quả của I2 |

## Nguồn

- OpenFedLLM: [arXiv 2402.06954](https://arxiv.org/abs/2402.06954v1)
- Survey: [arXiv 2503.12016](https://arxiv.org/html/2503.12016v3), [arXiv 2504.21099](https://arxiv.org/html/2504.21099v1)
- FFA-LoRA: [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4e243e95c913b367775d71d7182b99d9-Abstract-Conference.html)
- FLASC: [arXiv 2406.05233](https://arxiv.org/pdf/2406.05233)
- FLoRA: [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28312c9491d60ed0c77f7fff4ad86dd1-Abstract.html)
- FedEx-LoRA: [ACL 2025](https://aclanthology.org/2025.acl-long.67)
- LoRA-FAIR: [arXiv 2411.14961](https://arxiv.org/abs/2411.14961v3)
- FRLoRA: [ICLR 2025](https://iclr.cc/virtual/2025/poster/28955)
- FedSA-LoRA: [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f53a37f820d5be5930415d964f4a0187-Abstract-Conference.html)
- FedDPA: [NeurIPS 2024](https://neurips.cc/virtual/2024/poster/93668)
- HetLoRA: [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.717)
- FedMLLM: [arXiv 2411.14717](https://arxiv.org/html/2411.14717v2)
- FediLoRA: [arXiv 2509.06984](https://arxiv.org/pdf/2509.06984)
- SNIFFER: [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Qi_SNIFFER_Multimodal_Large_Language_Model_for_Explainable_Out-of-Context_Misinformation_Detection_CVPR_2024_paper.html)
- FakeSV-VLM: [arXiv 2508.19639](https://arxiv.org/abs/2508.19639)
- VMID: [arXiv 2411.10032](https://arxiv.org/abs/2411.10032v1)
- Schuster và cs.: [EMNLP 2019](https://arxiv.org/pdf/1908.05267)
- Clark và cs.: [EMNLP 2019](https://aclanthology.org/D19-1418/)
- Utama và cs.: [EMNLP 2020](https://aclanthology.org/2020.emnlp-main.613)
- Zhao và cs.: [ICML 2021](https://proceedings.mlr.press/v139/zhao21c.html)
- Menon và cs.: [ICLR 2021](https://arxiv.org/abs/2007.07314)
- DoRA: [ICML 2024](https://icml.cc/virtual/2024/poster/35052)
- rsLoRA: [arXiv 2312.03732](https://arxiv.org/pdf/2312.03732)
