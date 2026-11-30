# FedFC-LLM: kế hoạch giải thích model (sinh lời giải thích và interpretability)

- **Ngày:** 30/11/2026. Các quyết định của phần A và phần B đã được duyệt ngày 30/11.
- **Trạng thái code (30/11, branch `explain-interpret`):**

  | Bước | Code | Kiểm trên laptop (không chạy LLM) | Lệnh trên server |
  |---|---|---|---|
  | EG0 | `qwen_video.py`, `fedavg_lora.py`, `explain_llm.py` | kiểm tĩnh; loss căn đúng vị trí (model giả) | `runs.md` A8 |
  | EG1 | `explain_llm.py` | ROUGE-L tính tay | `runs.md` B9, D1 |
  | EG2 | `explanation_targets.py` | kiểm tĩnh | `runs.md` C3 |
  | EG3 | chỉ đổi config (`explanation.weight=0.5`, `explanation.targets`) | – | `runs.md` C4 |
  | EG4 | `explain_llm.py`; dòng "Trung thực": `analyze_llm.py faithfulness` | `faithfulness` đúng trên JSON giả | `runs.md` B9, C4, B10 (laptop) |
  | EG5 | chưa có (bảng cho người chấm, chỉ cần ở cuối) | – | – |
  | IN0 | `interpret_llm.py --analysis check` | kiểm tĩnh | `runs.md` B4 |
  | IN1 | `interpret_llm.py --analysis occlusion` | tách câu đúng | `runs.md` B6 |
  | IN2 | `interpret_llm.py --analysis ablation` | kiểm tĩnh | `runs.md` B5 |
  | IN3 | `analyze_llm.py groups` | chạy đúng trên 40 record dev thật | `runs.md` B10 (laptop) |
  | IN4a–b | `interpret_llm.py --analysis lora` | độ lớn khớp cách tính trực tiếp; chia nhóm đúng | `runs.md` B7 |
  | IN4c | `fedavg_lora.update_conflict` | cosine khớp cách tính trực tiếp (lệch 1,1·10⁻¹⁶) | `runs.md` B2 (có cờ) |
  | IN5 | chưa có (tuỳ chọn, làm sau cùng) | – | – |

  - Bước kiểm trên server, `scripts/check_llm.py` (bước A8 trong `reviews/runs.md`, 13 dòng `PASS`), chạy mọi phần trên vài claim thật và chưa chạy.
  - **IN1 che frame bằng cách đặt các hàng `pixel_values_videos` của cặp frame đó về 0**, thay vì xử lý lại frame. Hai cách tương đương, vì giá trị 0 sau chuẩn hoá chính là màu trung bình của CLIP. `check_llm.py` kiểm điều này trên claim thật.
  - **Đóng góp ở IN1 cộng dồn theo số đơn vị:** claim dài có nhiều từ hơn, nên phần đóng góp của claim lớn hơn. Vì vậy IN1 báo cả tỉ lệ đóng góp lẫn đóng góp lớn nhất của một đơn vị trong từng loại input.
- **Hai phần:**
  - **Phần A (EG0–EG6):** model tự viết lời giải thích kèm verdict.
  - **Phần B (IN0–IN5):** interpretability, tức đo xem model thật sự dựa vào phần nào của input và phần nào của mạng để quyết định.
  - Phần B cũng là chuẩn để kiểm lời giải thích của phần A có trung thực không (EG4).
- **Phụ thuộc:** run FedAvg P2.4 (`reviews/llm_video_plan.md`). Mọi bước dùng GPU chạy trên server A6000, theo cách của `reviews/runs.md`.
- **Giả định:** "explanation generation" là để model viết 2–3 câu giải thích kèm verdict của nó.
  - Hiện method chỉ đọc logit `Yes`/`No` ở token đầu, chưa sinh văn bản.
  - Nếu ý bạn là phần XAI của FedFC (giải thích bằng cách bỏ bớt evidence), phần A không áp dụng.

# Phần A. Sinh lời giải thích

## Lời giải thích tốt là gì

| Tiêu chí | Nghĩa | Đo ở |
|---|---|---|
| Nhất quán | không mâu thuẫn với verdict mà model đưa ra | EG4 |
| Bám input | chỉ dựa vào những gì thấy trong video, nghe trong transcript và đọc trong claim | EG4 |
| Phụ thuộc video | đổi video thì lời giải thích đổi theo | EG4 |
| Đúng lý do | khớp với lý do của fact-checker | EG4 (tham khảo), EG5 (người chấm) |

## 0. Audit rationale có sẵn (đo ngày 30/11 trên 8.066 claim có nhãn)

| Nguồn | Có ở | Độ dài (trung vị / p90) | Có từ khoá nguồn ngoài¹ | Ghi chú |
|---|---:|---:|---:|---|
| TRUE `summary_rationales.synthesized_rationale` | 100% | 133 / 163 token | 33–34% | 93% nói thẳng rating ("rated as 'True'") |
| TRUE `original_rationales.main_rationale` | 100% | 29 / 52 token | 8–10% | trích từ bài Snopes |
| Veritas `integrity.explanation` | **0%** | – | – | nhãn mà repo đang dùng không có lời giải thích nào |
| Veritas authenticity của video (`media_verdicts`) | gần 100% | 55 / 70 token | 28–33% | nói video thật hay bị sửa, và bối cảnh thật |
| Veritas `context_coverage` | 38% (train) | 52 / 64 token | 55% (train) | 99,6% số claim có trường này là Intact |
| Veritas `veracity` | 44% (train) | 53 / 68 token | 19–29% | có ở 100% claim Intact, nhưng chỉ 8,9% claim Compromised |

¹ Regex: Snopes, review, article, according to, reported, told, source, URL. Đây là cận dưới: ngày tháng và tên người lấy từ bài fact-check không bị đếm.

- Mọi lời giải thích đều bằng tiếng Anh, kể cả khi claim viết bằng ngôn ngữ khác.
- Lời giải thích Veritas do 4 LLM viết sau khi đọc bài review (gpt-5.2, claude-sonnet-4.5, llama-4, gemini-2.5-pro).
- **Mâu thuẫn với nhãn:** lời giải thích authenticity dùng các từ "misrepresented / misleading / out of context" ở 29,5% claim Intact rectified (train), gần bằng mức 28,7% ở claim Compromised. Lý do là bản viết lại vẫn mang lời giải thích viết cho claim gốc.

**Kết luận:**

1. Rationale gốc được viết từ bài fact-check, nên chứa thông tin ngoài input. Model của ta chỉ thấy video, transcript và claim. Train thẳng trên rationale gốc là dạy model bịa ra ngày tháng, tên người và nguồn.
2. Veritas không có lời giải thích cho nhãn integrity. Các trường thay thế thì có mặt tuỳ theo nhãn (lộ nhãn qua văn phong), hoặc mâu thuẫn với nhãn.

## Đề xuất

Làm theo ba bước, và có thể dừng sau bước đầu:

1. **EG1 – mức sàn:** cho model hiện có tự viết lời giải thích sau khi dự đoán. Không train thêm.
2. **EG2 + EG3 – cải thiện:**
   - tại mỗi client, model gốc frozen viết một lời giải thích "bám input" cho từng claim train. Lúc viết, model được nhìn nhãn thật và rationale gốc làm gợi ý;
   - lọc các lời giải thích đó;
   - train LoRA đa nhiệm (đáp án trước, lời giải thích sau) trong cùng vòng FedAvg.
3. **EG4 + EG5 – đánh giá:** chỉ số tự động trên dev; test và người chấm một lần ở cuối.

**Vì sao không chọn các cách khác:**
- **Train thẳng trên rationale gốc:** bị loại vì hai kết luận audit ở trên.
- **Dùng một LLM lớn bên ngoài để viết target hoặc chấm điểm:** phải gửi dữ liệu ra dịch vụ ngoài, và trái với thiết lập federated (dữ liệu không rời client).
- **Chỉ làm EG1:** rẻ, nhưng lời giải thích là hợp lý hoá sau khi đã có đáp án, không được train để bám input.

## EG0. Định dạng đầu ra và cờ config

- **Lý do:** thêm phần sinh lời giải thích mà không đổi các run P2.x (quy tắc 5). Điểm phân loại vẫn đọc ở token đầu như P2.2/P2.3, để các kết quả so sánh được với nhau.
- **Sửa:**
  - Đáp án của model có dạng `Yes` hoặc `No`, xuống dòng, rồi `Explanation: <2–3 câu tiếng Anh>`.
  - Config mới:
    - `explanation.weight` mặc định 0, tức giữ đúng hành vi cũ;
    - `explanation.max_tokens` 128;
    - `explanation.targets` mặc định null.
  - Sinh lời giải thích bằng greedy decoding (tất định), sau token đáp án có logit lớn hơn. Lời giải thích luôn bằng tiếng Anh.
  - Script mới `scripts/explain_llm.py --run RUN_DIR --split dev|test`:
    - ghi `explanations_{split}.json` (record_id, nhãn, dự đoán, lời giải thích);
    - ghi các chỉ số của EG4.
- **Trạng thái (30/11): code đã viết.**
  - `configs/llm_video.yaml` có thêm khối `explanation`.
  - `src/model/qwen_video.py`: `explanation_tail`, `explanation_loss`, `explain` (greedy; `repetition_penalty` 1,0 truyền thẳng vào `generate`, để bỏ qua `generation_config.json` của Qwen).
  - `src/federated/fedavg_lora.py`: đường loss mới chỉ chạy khi `weight > 0` và claim có target. Code từ chối hai cấu hình: `weight > 0` mà không có target; lời giải thích cùng với label DP.
  - Script mới `scripts/explain_llm.py`.
- **Kiểm chứng:**
  - **Laptop, đạt (30/11):**
    - pyflakes, compileall;
    - kiểm công thức bằng một model giả, không có LLM: loss căn đúng vị trí, tức bằng 0 khi logit dự đoán đúng token kế tiếp, còn bản lệch một vị trí cho loss lời giải thích bằng 20; tổng loss = đáp án + λ × lời giải thích;
    - ROUGE-L đúng giá trị tính tay.
  - **Server, chưa chạy:** `scripts/check_llm.py` (bước A8 trong `reviews/runs.md`). Với `weight=0` cùng một file target, adapter phải giống hệt từng bit run không có target. Còn `weight=0,5` phải làm đổi adapter và ghi loss lời giải thích.
  - Với `weight=0`, code chạy đúng các lệnh cũ theo đúng thứ tự, nên kết quả giống code ở commit `582a90e`.
- **Tiêu chí đạt:** `check_llm.py` in 7 dòng `PASS`.
- **Chưa làm ở bước này:** dòng "học thuộc" của EG4 chỉ tính được khi đã có target của EG2; dòng "trung thực" cần kết quả của IN1.

## EG1. Mức sàn: giải thích sau khi dự đoán, không train thêm

- **Lý do:** cần biết model hiện có tự giải thích tốt tới đâu trước khi tốn công train.
- **Sửa:** chạy `explain_llm.py` trên dev cho hai model: zero-shot (P2.2) và FedAvg (P2.4).
- **Kiểm chứng:** các chỉ số EG4 trên dev, theo từng client.
- **Tiêu chí đạt:** chỉ báo cáo; đây là mức sàn của EG3.

## EG2. Tạo target "bám input" tại từng client

- **Lý do:** rationale gốc chứa thông tin ngoài input, và Veritas thiếu lời giải thích cho nhãn integrity. Cần target nêu được lý do mà model thật sự thấy được trong input.
- **Sửa:**
  - Tại mỗi client, model gốc frozen viết target cho từng claim train. Model gốc là bản công khai, giống nhau ở mọi client, và không được train.
    - Model đọc video + transcript + claim như khi dự đoán.
    - Ngoài ra, model được nhìn thêm hai thông tin đặc quyền: nhãn thật, và rationale gốc. TRUE dùng `synthesized_rationale`. Veritas dùng lời giải thích authenticity của video, cộng `context_coverage` hoặc `veracity` nếu có.
  - Prompt yêu cầu: 2–3 câu tiếng Anh, giải thích vì sao claim đúng hay không đúng, chỉ dựa vào những gì thấy trong video hoặc nghe trong transcript. Không nhắc nguồn bên ngoài; không đưa ngày tháng hay tên người không có trong video và transcript.
  - Target nằm lại ở client đó và chỉ dùng để train, giống dữ liệu. Không gửi đi đâu.
  - **Lọc:** chỉ giữ target nào đạt cả ba điều kiện.
    1. Không chứa từ khoá nguồn ngoài (regex của mục 0).
    2. Nhất quán với nhãn: model gốc chỉ đọc claim + target (không có video), rồi trả lời Yes/No khớp nhãn thật.
    3. Dài từ 20 đến 120 token.
  - Rationale gốc chỉ là gợi ý lúc tạo target. Nó không bao giờ vào input của model, kể cả khi train lẫn khi dự đoán; quy tắc "không bao giờ là input" giữ nguyên. Tuy vậy, đây là một cách dùng mới của các trường đang bị cấm, nên cần bạn duyệt (quy tắc 4, quyết định 1).
- **Kiểm chứng:**
  - tỉ lệ target giữ lại, theo từng client và từng nhãn;
  - tôi đọc 20 target mỗi client, chọn ngẫu nhiên với seed 42, sau khi bạn chép file về laptop.
- **Tiêu chí đạt:**
  - giữ lại ít nhất 70% ở mỗi client và mỗi nhãn;
  - tỉ lệ giữ lại của hai nhãn chênh nhau không quá 10 điểm, để văn phong target không lộ nhãn.
- **Chi phí:** khoảng 6–7 giờ GPU cho 6.587 claim train (ước tính: khoảng 3 giây mỗi claim gồm đọc input và viết 80 token).

## EG3. Train đa nhiệm trong FedAvg

- **Lý do:** model phải tự sinh lời giải thích bám input khi không còn gợi ý.
- **Sửa:**
  - Loss = cross-entropy của đáp án + λ × cross-entropy trung bình trên các token của lời giải thích. λ = 0,5, cố định, không grid.
  - Claim bị loại ở EG2 chỉ có loss đáp án.
  - `logits_to_keep` bằng độ dài đáp án cộng lời giải thích (tối đa khoảng 130 vị trí) thay vì 1. Bộ nhớ tăng không đáng kể.
  - Các thứ khác giữ như P2.4: LoRA, lr, số round, patience, và chọn round theo macro-F1 dev.
  - Run: `llm_fedavg_expl_s42`.
- **Kiểm chứng:** macro-F1 dev và test như P2.4; các chỉ số EG4 trên dev.
- **Tiêu chí đạt:**
  - macro-F1 dev của mỗi client không thấp hơn P2.4 quá 0,02 (nằm trong nhiễu một seed);
  - lời giải thích tốt hơn EG1 ở hai chỉ số "nguồn ngoài" và "phụ thuộc video" của EG4.

## EG4. Đánh giá tự động (dev; test một lần ở cuối)

| Chỉ số | Cách đo | Tốt khi |
|---|---|---|
| Nhất quán | model gốc chỉ đọc claim + lời giải thích, trả lời Yes/No; so với dự đoán của model | gần 100% |
| Nguồn ngoài | tỉ lệ lời giải thích có từ khoá nguồn ngoài (regex mục 0) | gần 0 |
| Phụ thuộc video | sinh lại sau khi đổi video bằng video của claim khác (như P2.5, 1 lần); ROUGE-L giữa hai lời giải thích | thấp |
| Phụ thuộc transcript | như trên, đổi transcript | thấp |
| Gần rationale gốc | ROUGE-L với `main_rationale` (TRUE) và với lời giải thích authenticity (Veritas) | chỉ báo cáo, vì rationale gốc chứa thông tin ngoài input |
| Học thuộc | tỉ lệ lời giải thích test có một chuỗi 8 từ trùng với target train | thấp |
| Trung thực (dùng IN1 ở phần B) | lời giải thích trích câu transcript nào thì câu đó có nằm trong 3 câu có đóng góp lớn nhất không; lời giải thích nói về hình ảnh thì việc che video có làm margin đổi đáng kể không | cao |

- ROUGE-L tự viết (dựa trên dãy con chung dài nhất), không thêm thư viện.
- Chi phí cho mỗi model trên dev: 1 lần sinh và 2 lần sinh lại sau khi đổi video / transcript, tức 3 × 582 claim × khoảng 3 giây, khoảng 1,5 giờ (ước tính).

## EG5. Người chấm (một lần, ở cuối)

- **Lý do:** chỉ số tự động không đo được "đúng lý do".
- **Sửa:**
  - Chọn trước 50 claim test mỗi client (ngẫu nhiên, seed 42).
  - Mỗi claim có hai lời giải thích, của EG1 và của EG3, xếp ngẫu nhiên để người chấm không biết lời nào của model nào.
  - Chấm thang 3 mức cho ba câu hỏi: lý do có đúng không, có bám video/transcript không, có bịa thông tin không.
- **Tiêu chí đạt:** EG3 tốt hơn EG1 ở "bám input", và không kém ở "đúng lý do".

## EG6. Liên quan tới privacy

- **Target lộ nhãn:** target EG2 được tạo từ nhãn thật, nên train với nó phá vỡ bảo đảm của label DP (P2.7).
  - Quy định: không gộp EG3 với label DP.
  - Nếu sau này cần cả hai, target phải tạo từ nhãn đã che (sau randomized response) và không dùng rationale gốc. Khi đó target chỉ là post-processing của nhãn đã che, giống PV7.
  - Vòng này chưa làm.
- **Chép lại dữ liệu train:** đo bằng chỉ số "học thuộc" ở EG4.
- **Không đổi:** kích thước gửi đi (vẫn chỉ LoRA, 161,5 MB mỗi chiều) và những gì rời client.

## Chi phí GPU trên server (ước tính, chưa đo)

| Việc | Giờ GPU |
|---|---:|
| EG0: kiểm fingerprint | dưới 1 |
| EG1: sinh và đổi video / transcript trên dev cho 2 model | khoảng 3 |
| EG2: tạo target cho 6.587 claim train | khoảng 6–7 |
| EG3: một run FedAvg có lời giải thích | như P2.4 (24–37), cộng khoảng 5% |
| EG4: chỉ số trên dev cho model EG3 | khoảng 1,5 |
| Test cuối cho EG1 và EG3 (sinh và đổi video / transcript) | khoảng 5 |

## Quyết định của phần A (bạn duyệt ngày 30/11)

| # | Quyết định | Đã chốt |
|---|---|---|
| 1 | Dùng rationale gốc làm gợi ý khi tạo target (EG2) | có. Các trường này vẫn không bao giờ vào input của model |
| 2 | Nguồn target | lời giải thích bám input do model gốc viết (EG2), không train thẳng trên rationale gốc |
| 3 | λ và độ dài lời giải thích | λ = 0,5; tối đa 128 token |
| 4 | Người chấm EG5 | 50 claim test mỗi client, chấm mù |
| 5 | LLM bên ngoài để chấm | không dùng |
| 6 | Vị trí trong lịch chạy server | EG1 ngay sau P2.4 và P2.5 vì rẻ; EG2–EG4 sau P2.6 và P2.7 vì tốn GPU (thứ tự chung ở cuối file) |

# Phần B. Interpretability của model

**Câu hỏi cần trả lời bằng số đo:**

1. **Từng claim:** frame nào, câu transcript nào, từ nào trong claim đẩy model về `Yes` hay `No`?
2. **Cả tập:** model dựa vào video, transcript hay claim nhiều đến đâu? Ở Veritas, model có đi đường tắt theo văn phong của claim viết lại không?
3. **Bên trong mạng:** LoRA học ở layer nào, module nào? Cập nhật của hai client có cùng hướng không?

**Nguyên tắc:**

- **Đo bằng thay đổi thật của đầu ra.** Che hoặc bỏ một phần input, chấm lại, xem đầu ra đổi bao nhiêu. Cách này trung thực theo đúng định nghĩa.
- **Không dùng attention weight làm lời giải thích**, vì hai lý do:
  - attention không phản ánh đúng thứ model dùng;
  - SDPA không trả attention weight. Muốn có phải chuyển sang eager attention, mà eager attention rất tốn bộ nhớ ở 2.000+ token.
- **Đại lượng chung là margin** m = logit(`Yes`) − logit(`No`) ở vị trí đáp án.
  - Đóng góp của một phần input = m khi đủ input − m khi che phần đó.
  - Dương nghĩa là phần đó đẩy model về SUPPORT.
- **Chạy trên dev.** Phân tích không dùng để chọn model, nên không đụng tới quy tắc về test. Test chỉ chạy một lần ở cuối, cho những số cần báo cáo.
- **Nơi chạy:** mọi phép đo có chạy model đều chạy trên server. Phân tích các file JSON chép về thì làm trên laptop, không chạy model.

## IN0. Code chung

- **Lý do:** các bước sau dùng chung một cách che input và tính margin.
- **Sửa (code đã viết 30/11):**
  - Script mới `scripts/interpret_llm.py --run RUN_DIR --split dev --analysis check|occlusion|ablation|lora`. `check` là IN0; ba phân tích còn lại là IN1, IN2 và IN4, thêm ngày 30/11.
  - Script ghi `interpret_{analysis}_{split}.json` vào thư mục run.
  - `load_run` trong `src/federated/fedavg_lora.py` nạp config, adapter của round đã chọn, dữ liệu và model. `explain_llm.py` cũng dùng hàm này.
  - Code train không đổi, trừ IN4c (đặt sau một cờ config).
- **Kiểm chứng:** margin khi đủ input phải khớp đúng `logit_yes − logit_no` trong `scores_dev.json` của run. Cách kiểm giống P2.5 kiểm với `metrics_dev.json`.
- **Tiêu chí đạt:** khớp ở mọi claim.

## IN1. Đóng góp của từng phần input trong từng claim (che từng phần)

- **Lý do:**
  - biết ở từng claim model nhìn vào đâu;
  - làm chuẩn để kiểm lời giải thích của phần A có trung thực không (dòng "Trung thực" ở EG4).
- **Sửa:** với mỗi claim dev, lần lượt che từng đơn vị dưới đây rồi chấm lại.
  - **Video:** che từng cặp frame (một lớp token thời gian; tối đa 8 cặp mỗi video).
    - Frame bị che được thay bằng frame tô màu trung bình của CLIP, tức bằng 0 sau chuẩn hoá.
    - Số token và vị trí thời gian giữ nguyên.
    - Đóng góp ghi kèm mốc giây của cặp frame.
  - **Transcript:** bỏ từng câu.
  - **Claim:** bỏ từng từ.
  - **Tổng hợp:** tỉ lệ đóng góp của video, transcript và claim, theo từng client và từng nhãn.
  - Chạy cho model FedAvg (P2.4) và model zero-shot (P2.2), để thấy LoRA thay đổi chỗ model nhìn ra sao.
- **Kiểm chứng:**
  - IN0;
  - tôi xem 20 claim mỗi client (chọn ngẫu nhiên, seed 42) dưới dạng hình: dải thời gian của frame và các câu transcript, tô màu theo đóng góp.
- **Tiêu chí đạt:** chỉ báo cáo.
- **Chi phí:** khoảng 35 lần chấm mỗi claim × 0,5 giây × 582 claim, tức khoảng 3 giờ mỗi model (ước tính).

## IN2. Bỏ hẳn từng loại input

- **Lý do:**
  - P2.5 đo bằng cách xáo, tức đưa input của claim khác vào. Bỏ hẳn input cho biết model còn làm được bao nhiêu khi thiếu hẳn một nguồn.
  - Quan trọng nhất là kiểm đường tắt văn phong ở Veritas, nơi probe chỉ đọc claim đã đạt 0,777.
- **Sửa:** chấm lại dev với ba biến thể, cho cả model zero-shot và model FedAvg:
  - không có video (prompt không có video nào);
  - transcript rỗng (`(none)`);
  - chỉ có claim (không video, không transcript).
- **Kiểm chứng:** macro-F1 dev của từng client ở mỗi biến thể; đặt cạnh kết quả P2.5.
- **Tiêu chí đạt:** chỉ báo cáo. Nếu biến thể "chỉ có claim" ở Veritas đạt từ 0,777 trở lên và gần bằng khi đủ input, bài phải ghi rõ: model chủ yếu đọc văn phong của claim.
- **Chi phí:** khoảng 0,5 giờ.

## IN3. Kết quả theo nhóm (không cần GPU)

- **Lý do:** biết model tốt hay kém ở đâu.
- **Sửa:** tính trên laptop từ `scores_dev.json` và `scores_test.json` đã chép về. Các nhóm:
  - TRUE: theo nền tảng (Twitter/X, YouTube, TikTok…);
  - Veritas: theo quý, theo claim gốc hay claim viết lại (`is_rectified`), theo ngôn ngữ của claim.
  - `is_rectified` chỉ dùng để chia nhóm khi phân tích, không bao giờ vào model. Đây là cách audit và probe văn phong đã dùng.
- **Kiểm chứng:** macro-F1, accuracy và số claim của từng nhóm. Nhóm dưới 30 claim được ghi là "quá ít để kết luận".
- **Tiêu chí đạt:** chỉ báo cáo.

## IN4. LoRA học ở đâu

- **Lý do:**
  - biết phần nào của mạng mang kiến thức mới học;
  - có số để viết bài, và để chọn rank hay module cho các thí nghiệm sau.
- **Sửa:**
  - **(a) Độ lớn cập nhật:** tính ‖(α/r)·B·A‖ theo từng layer và từng loại module (q, k, v, o, gate, up, down), từ adapter của round đã chọn. Không cần chạy model.
  - **(b) Tắt LoRA theo nhóm, rồi chấm dev và đo mức giảm macro-F1:**
    - tắt riêng từng loại module: 7 lần;
    - tắt riêng từng khối 7 layer (0–6, 7–13, 14–20, 21–27): 4 lần.
  - **(c) FL:** trong mỗi round, tính độ tương đồng cosine giữa cập nhật LoRA của TRUE và của Veritas, theo loại module. Đây là cùng ý với chẩn đoán `update_conflict` của FedFC.
    - Cần thêm vào code train, sau cờ `interpretability.update_conflict`, mặc định false.
    - Cờ chỉ ghi thêm vào `history.json`, không đổi kết quả train.
- **Trạng thái của (c) (30/11): code đã viết.**
  - Hàm `update_conflict` trong `src/federated/fedavg_lora.py`, đặt sau cờ `interpretability.update_conflict`.
  - Cosine tính trên cập nhật thực của weight, ΔW = (α/r)·(B·A sau round − B·A đầu round), cho mọi module của cùng một loại. Phép tính dùng `trace((B₁ᵀB₂)(A₂A₁ᵀ))` trên ma trận r×r, nên không phải dựng ΔW đầy đủ.
  - Mỗi round ghi vào `history.json`: `update_cosine_q` … `update_cosine_down`, `update_cosine_all`, và độ lớn cập nhật của từng client.
- **Kiểm chứng:**
  - (b): tắt toàn bộ LoRA phải ra đúng macro-F1 zero-shot của P2.2;
  - (c), laptop, đạt (30/11): trên tensor ngẫu nhiên, cosine tính qua trace khớp cosine tính trực tiếp trên ΔW đầy đủ (lệch tối đa 1,1·10⁻¹⁶); độ lớn cập nhật cũng khớp;
  - (c), server, chưa chạy: `scripts/check_llm.py`. Bật cờ và tắt cờ phải cho adapter giống hệt từng bit.
- **Tiêu chí đạt:** đạt hai kiểm chứng trên; các số còn lại chỉ báo cáo.
- **Chi phí:** (b) là 11 lượt chấm dev, khoảng 1–1,3 giờ; (a) và (c) không đáng kể.
- **Lưu ý thời điểm:** muốn có (c) cho run chính thì phải viết code và bật cờ trước khi chạy P2.4.

## IN5 (tuỳ chọn). Probe biểu diễn bên trong

- **Lý do:** tìm xem model mã hoá nhãn và văn phong "viết lại" của Veritas ở layer nào, và LoRA thay đổi điều đó ra sao.
- **Sửa:**
  - Lưu hidden state của từng layer tại vị trí đáp án, cho mọi claim train và dev.
  - Train probe hồi quy logistic (viết bằng torch, không thêm thư viện) cho ba đích: nhãn, `is_rectified` (chỉ Veritas), và ngôn ngữ của claim.
  - So model gốc với model FedAvg.
- **Kiểm chứng:** độ chính xác của probe trên dev, theo từng layer.
- **Tiêu chí đạt:** chỉ báo cáo.
- **Chi phí:** khoảng 1–1,5 giờ chạy forward. Lưu trữ khoảng 1,4 GB (28 layer × 3.584 × 2 byte × 7.169 claim).

## Chi phí GPU của phần B (ước tính, chưa đo)

| Việc | Giờ GPU |
|---|---:|
| IN1: che từng phần, 2 model | khoảng 6 |
| IN2: bỏ hẳn từng loại input, 2 model | khoảng 0,5 |
| IN4b: tắt LoRA theo nhóm | khoảng 1–1,3 |
| IN5 (tuỳ chọn) | khoảng 1–1,5 |
| IN3, IN4a, IN4c | không đáng kể |

## Quyết định của phần B (bạn duyệt ngày 30/11)

| # | Quyết định | Đã chốt |
|---|---|---|
| 1 | Bật ghi `update_conflict` cho run P2.4 (IN4c). Cờ này không đổi kết quả train | có. Code phải xong trước khi chạy P2.4 |
| 2 | Cách che frame ở IN1 | frame màu trung bình (bằng 0 sau chuẩn hoá) |
| 3 | Chạy trên split nào | dev cho mọi phân tích; test chỉ cho số cần báo cáo, một lần ở cuối |
| 4 | Có làm IN5 không | có, nhưng làm sau cùng nếu còn GPU |

# Thứ tự chung cho phần A và phần B

1. **Code, trên laptop, chỉ kiểm tĩnh:** EG0, IN0 và IN4c. Phải xong **trước P2.4**, vì IN4c cần có trong run chính.
2. **Server:**
   - kiểm fingerprint cho EG0 và IN4c;
   - phần A trong `reviews/runs.md`;
   - P2.2 và P2.4 (bật `interpretability.update_conflict=true`), rồi P2.5.
3. IN2, IN3, IN1 và IN4a–b, trên model P2.4 và P2.2: khoảng 8 giờ.
4. EG1: khoảng 3 giờ.
5. P2.6 và P2.7, theo plan chính.
6. EG2, EG3, rồi EG4 (kể cả dòng "Trung thực" dùng IN1).
7. IN5, nếu còn GPU.
8. Cuối cùng: test cho EG1, EG3 và các số interpretability cần báo cáo; sau đó EG5.
