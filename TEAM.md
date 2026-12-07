# LAB 21 · Nhóm

Tên nhóm: HoangXuanLinh (cá nhân) · Lớp: L3B · Repo: K5-L3B-Track3-Day21-HoangXuanLinh-2A202604017-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Hoàng Xuân Linh (trưởng nhóm) | 2A202604017 | Làm toàn bộ CP1–CP4 (bài cá nhân) | có |

# Cá nhân

## HoangXuanLinh-2A202604017

- Checkpoint đã làm: CP1 / CP2 / CP3 / CP4
- Đã làm gì: Chạy và đọc mask audit (CP1), train LoRA r=16 all-linear trên 1040 row tool-call bằng Colab T4 (CP2), so sánh base (zero/few) với adapted trên 60 task dev × k=3 kèm regression SQL (CP3), rồi export GGUF f16/Q8_0/Q4_K_M và chạy lại 30 task dev qua llama-server (CP4). Xử lý OOM ở bước 3 (giảm batch) và lỗi llama.cpp không thấy GPU ở bước 4 (thiếu thư viện CUDA 12), viết REPORT và nhận xét mask audit.
- Đóng góp: 100%
