# Bước 4b — E1: lock-in của thuần CL theo α và nhiễu (H1)

Cấu hình: `configs/experiments/e1_lockin.yaml` (12 ô, β=0, 200 run × 200 agent,
seed 0, T=⌈150/α⌉). Code mô phỏng ở commit `8669b4e`. `meta.json` ghi `git_dirty=true` chỉ vì
`scripts/analyze_e1.py` (chưa commit lúc đó, không ảnh hưởng mô phỏng) được tạo trong khi chạy.
Phân tích: `scripts/analyze_e1.py` → `results/e1_lockin/analysis.{md,json}`.

## Kết quả (F_lock, CI 95% bootstrap theo run)

| gap \ α | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| 0.05 | 0.104 | 0.384 | 0.582 | 0.713 |
| 0.1  | 0.104 | 0.385 | 0.583 | 0.713 |
| 0.2  | 0.110 | 0.392 | 0.586 | 0.715 |

(CI mỗi ô rộng khoảng ±0.003–0.005.)

Fit logit(F_lock) ~ a + b·α + c·gap: b = +14.7 [14.6, 14.8], c = +0.21 [0.10, 0.32].
Đơn điệu theo α ở cả 3 mức gap. Theo luật đã ghi trước: **H1 được ủng hộ**.

## Đọc kết quả một cách thận trọng

1. **Phần "α" của H1 mạnh và rõ.** F_lock tăng đơn điệu theo α, hiệu ứng lớn
   (0.10 → 0.71), vượt xa CI.
2. **Phần "nhiễu" của H1 gần như không có ý nghĩa thực tế.** c khác 0 về thống kê
   nhưng gap tăng 4× (0.05 → 0.2) chỉ đổi F_lock ≤ 0.006 (0.104 → 0.110 ở α=0.02).
   Giả thuyết giải thích (chưa kiểm): nhiễu do *chọn tay* (lấy mẫu) lấn át nhiễu
   *độ lớn reward*, nên đổi độ rộng nhiễu reward ít ảnh hưởng. Đây là dự đoán
   trước đó của tôi ("lock-in tăng theo nhiễu") đã sai về độ lớn; ghi nhận là kết quả âm.
3. **Mô hình logit tuyến tính theo α là dạng hàm sai.** Độ dốc logit giảm mạnh
   (≈56, 16, 6 trên mỗi đơn vị α giữa các mức liên tiếp). Kết luận về dấu và tính đơn
   điệu vẫn đúng, nhưng hệ số b = 14.7 không nên được trích như một "độ nhạy" cố định.
4. **α=0.02 chưa hội tụ ở τ=150:** còn 10% agent "undecided" (p_opt<0.98 và
   không tay nào ≥ 0.98), nên 0.104 là cận dưới của lock-in cuối cùng. Với
   α ≥ 0.1 phần undecided ≤ 0.2%. Nghĩa là đường cong thật có thể bớt "dốc" ở
   α nhỏ hơn bảng cho thấy; chưa nên nói F_lock → 0 khi α → 0.
5. Cả 12 ô cho F_lock(α=0.1, gap=0.1) = 0.583, khớp E0 (0.584) và chẩn đoán Bước 2
   (0.593).

## Việc còn mở trước khi sang E2
- Nếu muốn khẳng định hướng Börgers–Sarin (F_lock → 0 khi α → 0), cần chạy thêm
  α=0.01 (T=15000) và 0.005 (T=30000), hoặc kéo dài τ cho α=0.02. Ước tính vài phút CPU.
- Nên dùng α ∈ {0.05, 0.1, 0.2} làm trục chính cho E2 vì chúng đã hội tụ ở τ=150;
  α=0.02 cần T dài hơn hoặc phải báo cáo kèm F_undecided.

## Bổ sung E1b — α nhỏ và kiểm hội tụ (gap=0.1, β=0)

Config `configs/experiments/e1b_small_alpha.yaml`; kết quả `results/e1b_small_alpha/`.

| α | τ=αT | F_lock [CI] | F_ok | F_undecided |
|---|---|---|---|---|
| 0.005 | 150 | 0.000 [0.000, 0.000] | 0.845 | 0.155 |
| 0.01  | 150 | 0.014 [0.013, 0.015] | 0.841 | 0.145 |
| 0.01  | 300 | 0.016 [0.014, 0.017] | 0.980 | 0.004 |
| 0.02  | 150 | 0.104 | 0.796 | 0.100 |
| 0.02  | 300 | 0.117 [0.114, 0.120] | 0.879 | 0.005 |

Đọc kết quả:
- **Khi đã hội tụ (undecided ≤ 0.5%), lock-in giảm rất nhanh theo α:**
  0.71 (α=0.2) → 0.58 → 0.385 → 0.117 (0.02) → 0.016 (0.01). Phù hợp hướng
  Börgers–Sarin (F_lock → 0 khi α → 0) và xác nhận ý 4 ở trên: 0.104 ở α=0.02
  quả là cận dưới (hội tụ cho 0.117, tăng khoảng 1 điểm phần trăm).
- **α=0.005 chưa hội tụ ở τ=150** (15.5% undecided), nên F_lock=0.000 chỉ nói
  "chưa có lock-in *tại thời điểm này*", không phải giá trị cuối. Không dùng
  ô này làm bằng chứng cho F_lock → 0; cần τ lớn hơn (T≥60000, ~5 phút) nếu muốn.
- Với α=0.01, t90 ≈ 9175 bước: thời gian học tăng ~1/α, đúng đánh đổi tốc độ
  ↔ lock-in mà coupling (E2) được kỳ vọng phá vỡ.
- **Hệ quả cho E2:** dùng α ∈ {0.02, 0.05, 0.1, 0.2} với τ=300 cho α=0.02
  (hoặc báo cáo F_undecided kèm theo); dải F_lock từ ~0.12 đến ~0.71 đủ rộng
  để suy B_eff.
