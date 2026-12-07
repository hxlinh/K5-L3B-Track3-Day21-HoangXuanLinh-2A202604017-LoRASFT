# LAB 21 · Báo cáo (1 trang)

Nhóm: Hoàng Xuân Linh (cá nhân) · Máy: Colab T4 (fp16) · Adapter: live do tôi train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-HoangXuanLinh-2A202604017-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/19e1bsjCX1xOe-ptWCgz7KxRoipVh_Kvq?usp=sharing · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5): đọc repo, giải thích output, soạn nháp REPORT và nhận xét mask audit; mọi số liệu lấy từ `results/`

## 1 · Mask audit
Với mask `decision`, chỉ quyết định cuối của mỗi dòng (`<tool_call>…</tool_call><|im_end|>`) được tính loss: 37/1194 token (3.1%) ở row mẫu A-0002, 3.08% trên toàn bộ dataset. System prompt, câu hỏi của người dùng, các lượt trước và mọi tool result chỉ là context: tool result là lời của database, train lên nó là dạy model tự bịa observation. Mode `everything` tính loss trên 100% token (kể cả tool result), và render cả trajectory thành một dòng chỉ giữ đúng prefix inference cho 1/4 lượt, nên dữ liệu được tách mỗi quyết định một dòng.

## 2 · Train
Config: LoRA r=16, α=32, dropout 0.05, all-linear (q/k/v/o/gate/up/down), lr 2e-4 cosine, warmup 10 step, 1 epoch, effective batch 8 (2 × accum 4), fp16, seed 21 · 10,092,544 tham số train (1.67%) · rows: 1040 (1058 trajectory → 782 PASS → 727 sau khử trùng → 1040 row tool-call, 0 task dev) · 130 step · thời gian: 11.8 phút.
Loss giảm từ 0.645 (step 5) xuống khoảng 0.002 từ step 60 trở đi. Nhưng đây là loss trên chính dữ liệu train, chỉ tính trên khoảng 33 token JSON rất khuôn mẫu mỗi dòng, nên nó chỉ cho thấy model khớp các row đã thấy, không cho biết model có làm đúng các task dev mới nhiều bước hay không. Vì vậy tôi không chọn hay đánh giá adapter theo loss mà theo pass^k ở §3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 task dev tool-call (và 60 task dev SQL), mỗi task 3 lượt, temperature 0.7, toàn bộ live trên Colab T4.

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (zero, để tham khảo) | zero | 0.07 | 16631 |
| base (prompt tốt nhất) | few | 0.27 | 13283 |
| adapted | zero | 0.97 | 3425 |
| regression: contract còn lại (SQL, cùng prompt few) | base → adapted | 0.17 → 0.28 | 1816 → 1539 |

Kết luận: trên contract tool-call, adapter (prompt zero) thắng prompt mạnh nhất của base (few-shot, 4 ví dụ) rõ rệt: pass^k 0.27 → 0.97 (58/60 task đúng cả 3 lượt; pass^1 0.30 → 0.99), và tốn ít token hơn khoảng 3.9 lần cho mỗi task giải được, vì prompt không cần ví dụ và gần như không có lượt hỏng. Base hỏng chủ yếu vì trả lời mà không gọi `get_shipment` và vì dừng sau một tool rồi nói "đã xong" khi database không đổi; adapter chỉ hỏng 2/180 lượt, đều do luật vận hành. Trên SQL (không train) không có regression, pass^k còn tăng 0.17 → 0.28, nhưng phần tăng đến từ format (0.68 → 0.96; lỗi "sai format" 58 → 8 lượt) chứ không phải SQL đúng hơn: lỗi kết quả lệch "30 vs 3 dòng" tăng 18 → 27 và xuất hiện lỗi JOIN `ambiguous column name`. Cái giá phải trả: một adapter chuyên cho contract tool, cần export và kiểm lại riêng (§4).

## 4 · Export
Merge (W + α/r·BA) → GGUF f16 → `llama-quantize` Q8_0 / Q4_K_M → `llama-server --jinja` (llama.cpp b12977, CUDA, T4), chạy lại 30 task dev đầu tiên × k=3, cùng task IDs và cùng tham số lấy mẫu (temperature 0.7, top_p 0.8, top_k 20) với lần chấm HF.

| file | MB | pass^k | pass^1 |
|---|---|---|---|
| trước export (HF, cùng 30 task) | — | 1.00 | 1.00 |
| n21-f16.gguf | 1198.2 | 0.97 | 0.99 |
| n21-Q8_0.gguf | 639.4 | 0.97 | 0.99 |
| n21-Q4_K_M.gguf | 396.7 | 0.97 | 0.99 |

GGUF mang chat template riêng (`template_in_gguf: true`) và format tool-call vẫn 1.00 ở cả ba file, nên template trong GGUF giữ đúng contract. Mỗi file hỏng đúng 1/90 lượt (f16 và Q8_0: A-0044, Q4_K_M: A-0084), ở task khác nhau và cùng loại lỗi luật mà bản HF cũng mắc trên 60 task (2/180 lượt), nên tôi đọc đây là nhiễu lấy mẫu hơn là mất mát do export: Q4_K_M nhỏ hơn f16 3 lần mà điểm như f16. Với 30 task × k=3, phép đo không phân biệt được mức chênh nhỏ hơn khoảng 1 task.

## 5 · Điều chúng tôi chưa chắc
- **Held-out nhưng cùng phân phối.** Task dev không có `task_id` nào trong train (script `assert`) và 0 câu hỏi trùng nguyên văn, nhưng dev gồm đúng 6 loại task như train (cancel, lookup, notify, reassign, reassign_notify, ticket) trên cùng một database. 0.97 đo tổng quát hoá trong phân phối, không nói gì về loại yêu cầu mới.
- **Mẫu nhỏ, một seed.** 60 task × k=3, một lần train (seed 21), một lần chấm. Mức tăng SQL +0.117 chỉ là 7/60 task và có thể dao động; chênh lệch 0.27 → 0.97 trên tool-call thì lớn hơn nhiều so với độ dao động đó.
- **Phân tích SQL "do format" là ước tính thô** từ các lý do FAIL hàng đầu trong `results/*.json`, không phải phép đo riêng.
- **Batch khi chấm.** Lần chạy bước 3 đầu tiên với `--batch 16` bị CUDA OOM ở mode few-shot (prompt dài). Tôi chạy lại toàn bộ 5 run với `--batch 4` (và `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`); batch chỉ đổi số lượt sinh song song (và seed của từng lượt), không đổi prompt, task, k hay temperature. Mọi số trong báo cáo là từ lần chạy lại này.
- **Thứ tự chạy mask audit.** Tôi chạy `--mode everything` trước `decision` để `results/mask_audit.json` lưu mask dùng để train (notebook gốc chạy ngược lại và sẽ ghi đè bằng mode everything).
- **Môi trường export.** Bản llama.cpp CUDA tải về không tìm thấy `libcudart.so.12` / `libcublas.so.12` trên Colab, nên `llama-server` lặng lẽ chạy trên CPU (`--list-devices` trả về `(none)`); lần chạy đó tôi dừng giữa chừng và không dùng. Sau khi trỏ `LD_LIBRARY_PATH` vào thư viện CUDA 12 có sẵn trong `dist-packages/nvidia/*`, server thấy `CUDA0: Tesla T4` và bước 4 chạy lại từ đầu trên GPU. Bước 4 chạy ở một phiên Colab khác bước 2–3 (cùng loại T4), dùng adapter đã lưu ra Drive.
- **HF và GGUF không so được từng lượt.** Bản HF chạy fp32 bằng `transformers`, bản GGUF chạy bằng llama.cpp: cùng tham số lấy mẫu nhưng bộ sinh số ngẫu nhiên khác nhau, nên chỉ so được ở mức tỉ lệ, không so từng lượt.

## 6 · Bonus: export với `--no-template-kwargs`
Chạy lại bước 4 y hệt (cùng 30 task, k=3, cùng 3 file GGUF) nhưng không gửi `chat_template_kwargs: {"enable_thinking": false}` cho `llama-server`. Kết quả ở `results/bonus/no-template-kwargs/`; `results/export.json` chính không bị ghi đè.

| file | pass^k: có kwargs → không kwargs | pass^1 | format | tokens / solved |
|---|---|---|---|---|
| n21-f16.gguf | 0.97 → 0.17 | 0.99 → 0.31 | 1.00 → 0.86 | 3016 → 5798 |
| n21-Q8_0.gguf | 0.97 → 0.13 | 0.99 → 0.28 | 1.00 → 0.88 | 2991 → 6132 |
| n21-Q4_K_M.gguf | 0.97 → 0.33 | 0.99 → 0.42 | 1.00 → 0.93 | 3019 → 6029 |

Lỗi chiếm đa số là "không có câu trả lời cuối" (57/90 lượt ở f16 và Q8_0, 42/90 ở Q4_K_M). Không có cờ này, template Qwen3 trong GGUF mặc định bật thinking và không chèn khối `<think></think>` rỗng vào cuối prompt, nên prompt lúc chạy không còn là prefix của text lúc train (đúng điều bước 1 kiểm). Model bắt đầu "suy nghĩ": số token sinh ra mỗi lượt tăng từ khoảng 93 lên 226–304, mỗi lần gọi gần chạm giới hạn 160 token, và lượt trả lời có `content` rỗng (phần suy nghĩ bị server tách ra hoặc bị cắt trước khi kịp gọi tool). Tôi suy ra cơ chế này từ số token và các episode mẫu, chưa đọc trực tiếp `reasoning_content` của server. Các task chỉ cần một tool call ngay (như lookup) vẫn có lượt PASS. Q4_K_M nhỉnh hơn f16 ở đây nhiều khả năng là nhiễu (một lần chạy, 30 task), không phải lợi ích của quantize. Bài học: một cờ template không nằm trong file GGUF mà nằm ở phía client, và thiếu nó thì cùng một file model rơi từ 0.97 xuống 0.17 mà không có lỗi nào được báo.
