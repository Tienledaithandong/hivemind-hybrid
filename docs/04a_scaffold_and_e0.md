# Bước 4a — Khung code và cổng E0

## Kết quả
- Khung `hivemind` (config, rng, envs, learners, coupling, population, metrics, stats,
  runner, io, tracking, experiments) + `scripts/run.py`, `scripts/check_e0.py`.
- `pytest`: **21 test xanh** (bất biến simplex, tái lập bit-giống theo seed, thuần
  imitation là no-op, một bước vector hoá khớp bản vòng lặp tham chiếu, metrics, I/O,
  TensorBoard thực sự ghi file). `ruff check` và `ruff format --check` sạch.
- **E0: 9/9 kiểm tra qua** (`python scripts/check_e0.py`), 200 run × 200 agent:

| Cấu hình | Chỉ số | Mới (se) | Tham chiếu Bước 2 | Kết luận |
|---|---|---|---|---|
| thuần CL α=0.1 | F_lock | 0.584 (0.0025) | 0.593 (0.0155) | z = −0.58 |
| thuần CL α=0.1 | F_ok | 0.416 | 0.407 | z = +0.58 |
| α=0.1, β ∈ {0.1, 0.5, 0.9} | F_lock | 0, 0, 0 | ≤ 0.02 | qua |
| α=0.1, β=0.1 | F_ok | 0.998 | ≥ 0.98 | qua |
| thuần imitation | p_opt cuối | 0.100000 | = 0.1 ± 1e-5 | qua |
| (0.05, 0.05) | t90 | 1380 (9) | 1444 (81) | z = −0.79 |
| (0.05, 0.5) | t90 | 1338 (10) | 1490 (108) | z = −1.40 |

Lưu ý: tham chiếu Bước 2 chỉ có 5 seed nên se của nó lớn; cổng chỉ chứng minh hai bản
cài đặt **không mâu thuẫn**, không chứng minh chúng giống hệt. Hai z của t90 cùng âm
(bản mới nhanh hơn ~5–10%); nằm trong ngưỡng nhưng cần theo dõi. Chưa có giải thích; không
suy diễn nguyên nhân khi chưa có dữ liệu.

## Tốc độ đo thật (thay cho ước tính ở Bước 3)
| Thiết bị | R×N | ms/bước |
|---|---|---|
| CPU 4 nhân | 200×200 | 4.6 |
| CPU 4 nhân | 200×1000 | 23.3 |
| RTX 3050 | 200×200 | 3.3 |
| RTX 3050 | 200×1000 | 14.0 |

GPU gần như không giúp ở N=200 (bị giới hạn bởi số lần gọi kernel). E0 chạy hết ~2.5
phút trên CPU. Ngân sách E2 ước lại: ~24 cấu hình × ~3 200 bước × 4.6 ms ≈ 6 phút CPU
(Colab free 2 vCPU: gấp 2–3 lần, vẫn nhỏ). Ngân sách cũ (~13 phút) quá cao.

## Điều chỉnh kế hoạch (phát hiện khi chạy thật)
1. **t90 bị kiểm duyệt khi lock-in cao.** Với β=0, p̄_opt không bao giờ vượt 0.9 nên t90 =
   T cho mọi run. t90 chỉ có nghĩa khi quần thể hội tụ; ở E1 (β=0) chỉ dùng F_lock, và
   luôn báo cáo tỉ lệ kiểm duyệt cạnh t90.
2. **Bootstrap suy biến khi không có sự kiện.** F_lock = 0 ở mọi run cho CI [0, 0], gây
   hiểu nhầm là "chính xác tuyệt đối". Với các ô F_lock ≈ 0 sẽ báo cáo thêm cận trên
   Clopper–Pearson 95% cho sự kiện "run có ≥ 1 agent lock-in" (0/200 → 1.8%). Sai số
   "±2 điểm %" ở Bước 3 chỉ đúng cho F_lock không sát 0.
3. **`seed` là seed của cả lô R run** (luồng ngẫu nhiên vector hoá), không phải "seed
   0–199". Quy ước đánh giá/tinh chỉnh vẫn giữ: đánh giá `seed: 0`, tinh chỉnh
   `seed ≥ 10000`.

## Việc chưa làm / rủi ro còn lại
- **Chưa có git repo** nên `meta.json` ghi `git_sha: unknown`. Cần `git init` + commit
  trước khi chạy E1+ để truy vết được code ↔ kết quả.
- Chưa có notebook Colab (làm ở 4e khi đã có thí nghiệm hoàn chỉnh); lệnh chạy nằm ở README.
- Mới có `cl` và `success`/`none`; các rule của H3 và E4 chưa cài (thêm bằng lớp + đăng ký,
  không sửa `Population`).
- Phép so sánh với baseline gốc dựa trên số liệu thống kê, không phải khớp từng bước
  (hai bản dùng RNG khác nhau). Phần cập nhật được kiểm bằng test tất định riêng.
