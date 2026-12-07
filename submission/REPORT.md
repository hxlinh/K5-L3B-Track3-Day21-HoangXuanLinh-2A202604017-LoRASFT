# LAB 21 · Báo cáo (1 trang)

Nhóm: Hoàng Xuân Linh (cá nhân) · Máy: Colab T4 (fp16) · Adapter: live do tôi train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-HoangXuanLinh-2A202604017-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: [điền link Drive] · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5): đọc repo, giải thích output, soạn nháp REPORT và nhận xét mask audit; mọi số liệu lấy từ `results/`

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
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | [số] |
| [điền file] | [số] | [số] |

[viết 1–2 câu: export có làm mất gì không? template có nằm trong GGUF không?]

## 5 · Điều chúng tôi chưa chắc
- **Held-out nhưng cùng phân phối.** Task dev không có `task_id` nào trong train (script `assert`) và 0 câu hỏi trùng nguyên văn, nhưng dev gồm đúng 6 loại task như train (cancel, lookup, notify, reassign, reassign_notify, ticket) trên cùng một database. 0.97 đo tổng quát hoá trong phân phối, không nói gì về loại yêu cầu mới.
- **Mẫu nhỏ, một seed.** 60 task × k=3, một lần train (seed 21), một lần chấm. Mức tăng SQL +0.117 chỉ là 7/60 task và có thể dao động; chênh lệch 0.27 → 0.97 trên tool-call thì lớn hơn nhiều so với độ dao động đó.
- **Phân tích SQL "do format" là ước tính thô** từ các lý do FAIL hàng đầu trong `results/*.json`, không phải phép đo riêng.
- **Batch khi chấm.** Lần chạy bước 3 đầu tiên với `--batch 16` bị CUDA OOM ở mode few-shot (prompt dài). Tôi chạy lại toàn bộ 5 run với `--batch 4` (và `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`); batch chỉ đổi số lượt sinh song song (và seed của từng lượt), không đổi prompt, task, k hay temperature. Mọi số trong báo cáo là từ lần chạy lại này.
- **Thứ tự chạy mask audit.** Tôi chạy `--mode everything` trước `decision` để `results/mask_audit.json` lưu mask dùng để train (notebook gốc chạy ngược lại và sẽ ghi đè bằng mode everything).
- [viết thêm sau bước 4: export]
