# LAB 21 · Báo cáo (1 trang)

Nhóm: Hoàng Xuân Lĩnh (cá nhân) · Máy: Colab T4 · Adapter: live do tôi train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-HoangXuanLinh-2A202604017-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/19e1bsjCX1xOe-ptWCgz7KxRoipVh_Kvq?usp=sharing · Công cụ AI đã dùng: Claude Code: đọc repo, giải thích output, hỗ trợ viết báo cáo.

## 1 · Mask audit
Với mask `decision`, chỉ quyết định cuối `<tool_call>…</tool_call><|im_end|>` mang loss: 37/1194 token (3.1%) ở row mẫu, 3.08% trên cả dataset. System prompt, câu hỏi, các lượt trước và mọi tool result chỉ là context: tool result là lời của database, train lên nó là dạy model tự bịa observation. Render cả trajectory thành một dòng chỉ giữ đúng prefix inference cho 1/4 lượt, nên mỗi quyết định là một dòng.

## 2 · Train
Config: LoRA r=16, α=32, all-linear, lr 2e-4 cosine, 1 epoch, effective batch 8, fp16, seed 21 · 10,092,544 tham số (1.67%) · rows: 1040 (1058 → 782 PASS → 727 khử trùng → 1040 row, 0 task dev) · thời gian: 11.8 phút.
Loss giảm 0.645 → khoảng 0.002, nhưng đó là loss trên dữ liệu train với khoảng 33 token JSON khuôn mẫu mỗi dòng: nó chỉ cho thấy model khớp row đã thấy, không cho biết model làm đúng task dev nhiều bước. Vì vậy tôi đánh giá bằng pass^k ở §3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất; zero chỉ được 0.07) | few | 0.27 | 13283 |
| adapted | zero | 0.97 | 3425 |
| regression: contract còn lại (SQL, cùng prompt few) | base → adapted | 0.17 → 0.28 | |

Kết luận: trên 60 task tool-call, adapter thắng prompt mạnh nhất của base rõ rệt (58/60 task đúng cả 3 lượt) và tốn ít token hơn khoảng 3.9 lần. Base hỏng vì trả lời không gọi `get_shipment` hoặc nói "đã xong" khi database không đổi; adapter chỉ hỏng 2/180 lượt, đều do luật vận hành. SQL không bị regression, nhưng phần tăng đến từ format (0.68 → 0.96) chứ không phải SQL đúng hơn: lỗi kết quả lệch "30 vs 3 dòng" tăng 18 → 27 lượt.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF, cùng 30 task) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 0.97 |
| n21-Q8_0.gguf | 639.4 | 0.97 |
| n21-Q4_K_M.gguf | 396.7 | 0.97 |

Template nằm trong GGUF (`template_in_gguf: true`), format vẫn 1.00. Mỗi file hỏng 1/90 lượt do lỗi luật, ở task khác nhau, và Q4_K_M nhỏ hơn 3 lần mà điểm như f16, nên tôi đọc đây là nhiễu lấy mẫu chứ không phải mất mát do export.

## 5 · Điều chúng tôi chưa chắc
- Dev là held-out theo `task_id` (0 câu trùng) nhưng cùng 6 loại task và cùng database với train: 0.97 là tổng quát hoá trong phân phối.
- 60 task × k=3, một seed: mức tăng SQL +0.117 chỉ là 7/60 task; phân tích "do format" là ước tính thô từ lý do FAIL.
- Bước 3 chạy `--batch 4` vì `--batch 16` bị CUDA OOM ở few-shot (cả 5 run chạy lại cùng batch). Bước 4 cần trỏ `LD_LIBRARY_PATH` vào thư viện CUDA 12 vì llama.cpp lặng lẽ chạy CPU; chạy ở phiên Colab khác bước 2–3, adapter lấy từ Drive.
- Mask audit chạy `everything` trước `decision` để `results/mask_audit.json` là mode dùng để train.

## 6 · Bonus (`results/bonus/`)
| thí nghiệm | kết quả (pass^k) |
|---|---|
| export `--no-template-kwargs` (30 task) | f16 / Q8_0 / Q4_K_M: 0.97 → 0.17 / 0.13 / 0.33 |
| `q_proj,v_proj` r=70 (10,035,200 tham số) vs all-linear r=16 (10,092,544) | tool 0.97 → 0.92 · SQL 0.28 → 0.25 |
| train cả hai contract (1407 row, cùng config) vs chỉ tool | tool 0.97 → 0.98 · SQL zero: base 0.00 / few 0.17 → adapted 0.97 · SQL few: 0.83 |

Không gửi `enable_thinking=false`, template trong GGUF bật thinking và bỏ khối `<think>` rỗng, nên prompt không còn là prefix của text train: token sinh ra mỗi lượt tăng khoảng 93 → 226–304, gần chạm giới hạn 160 token mỗi lần gọi, và đa số lượt hỏng vì "không có câu trả lời cuối", không có lỗi nào được báo. Bản chỉ-attention có loss gần như trùng all-linear nhưng hỏng 8/180 lượt so với 2/180 (dừng giữa chừng), cùng chiều với "LoRA Without Regret"; chênh 3/60 task với một seed chỉ là gợi ý.
Train cả hai contract: tool không bị kéo xuống (0.98, khác 0.97 một task), còn SQL được train thật thì vượt xa base tốt nhất (few 0.17; zero 0.00 vì sai format 180/180) với 299 so với 1816 token / task giải được. Lúc này LogiX không còn contract nào chưa train, nên "regression" chỉ đo được hai thứ: nhiễu chéo giữa hai contract (tool 0.97 → 0.98: không có) và độ bền với prompt lệch khỏi lúc train (SQL few 0.83 < zero 0.97: các ví dụ few-shot làm prompt không còn giống text train). Regression thật, tức năng lực ngoài hai contract, cần một benchmark thứ ba không train mà lab không có; tôi chưa đo được điều đó.
