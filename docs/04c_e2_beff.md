# Bước 4c — E2: coupling như tăng batch hiệu dụng B_eff (H2)

Cấu hình: `configs/experiments/e2a_pcl_calibration.yaml` (40 ô: α × B),
`e2b_coupled_grid.yaml` (24 ô: α × β, N=200), `e2c_t90_size_check.yaml` (4 ô kiểm tra,
ngoài kế hoạch). Seed 0, gap 0.1, evenly spaced, R=200 run. τ = α·t = 150 (α ≥ 0.05) và
300 (α = 0.02). Phân tích: `scripts/analyze_e2.py` → `results/e2b_coupled_grid/analysis.{md,json}`
và `figures/`; bản thăm dò t90 ở `analysis_t90.*`, `figures_t90/`.
`meta.json` của các ô ghi `git_dirty=true` vì mã mới chưa commit lúc chạy.

## P-CL: "cập nhật bằng trung bình B mẫu" nghĩa là gì
Mỗi agent, tại mỗi bước, rút B tay độc lập từ π hiện tại, nhận B reward độc lập và đi
theo **trung bình của B cập nhật CL**, tất cả tính từ cùng π trước bước:
π += α · (1/B) Σ_b r_b (e_{a_b} − π) = α (S − r̄ π), với S_a = (1/B) Σ_{b: a_b=a} r_b.
B=1 chính là CL thuần. Kỳ vọng của bước cập nhật không đổi theo B (cùng drift), phương
sai giảm ~1/B. Simplex được giữ (tổ hợp lồi của các cập nhật hợp lệ vì α·r ≤ 1). Agent
không tương tác. Cài đặt: `src/hivemind/batch_population.py`, bật bằng
`population.kind: batch` + `population.batch: B` (mặc định `coupled`, B=1; hai trường này
bị loại khỏi hash khi `kind=coupled` nên hash của mọi cấu hình E0/E1 không đổi, đã kiểm
23/23). Test mới trong `tests/test_batch_population.py` (B=1 khớp CL thuần từng bước,
simplex, kiểm định thống kê drift trung bình và tỉ lệ phương sai ≈ 1/4 ở B=4, validate
config). 26 test xanh, ruff sạch.

Sai khác so với kế hoạch: P-CL dùng **size = 20 agent/run** (agent độc lập nên chỉ cần
tổng số agent; đơn vị bootstrap vẫn là run) để rẻ hơn ~10×; e2c xác nhận F_lock không đổi
(0.029 vs 0.030, 0.001 vs 0.001) và t90 lệch ≤ 1.6% khi size=200. Thêm ô B=200 (= N) để
kiểm dự đoán (iii) đúng tại B=N.

## Kết quả
Đường chuẩn F_lock(B) (đơn điệu giảm ở mọi α, không có tăng đáng kể):

| B | α=0.02 | α=0.05 | α=0.1 | α=0.2 |
|---|---|---|---|---|
| 1 | 0.114 | 0.390 | 0.581 | 0.713 |
| 2 | 0.016 | 0.160 | 0.388 | 0.578 |
| 4 | 0 | 0.030 | 0.170 | 0.392 |
| 8 | 0 | 0.0005 | 0.028 | 0.164 |
| 16 | 0 | 0 | 0.001 | 0.029 |
| 32 | 0 | 0 | 0 | 0.001 |
| ≥64 | 0 | 0 | 0 | 0 |

Lưới coupled: ô β=0 khớp E1/E1b (0.117, 0.385, 0.583, 0.713). **Mọi ô β ≥ 0.01 đều có
F_lock = 0** (duy nhất ngoại lệ α=0.2, β=0.01: 0.0001).

B_eff suy từ F_lock (nội suy log-B, không ngoại suy): β=0 cho B_eff ≈ 1 (đúng như kỳ
vọng, kiểm tính đúng của suy diễn); mọi ô β>0 chỉ có **cận dưới**: ≥4 (α=0.02), ≥16
(0.05), ≥32 (0.1), ≥64 (0.2; riêng β=0.01 → 61 [45, ≥64]). Tức là F_lock bão hoà về 0
ở B ≈ 4–64, đường chuẩn không phân giải được B_eff lớn hơn.

## Phán quyết theo luật bác bỏ đã chốt
- (i) đơn điệu theo β: không có giảm đáng kể nào (0/20 cặp kề nhau); nhưng hầu hết các ô
  bị chặn cùng cận nên "đơn điệu" gần như hiển nhiên, ít thông tin.
- (ii) chồng nhau theo β/α: **0/5 cặp β/α chung có thông tin** (tất cả là cận dưới), nên
  không kiểm được; không có cặp nào vi phạm ngưỡng 1 bậc hai.
- (iii) F_lock coupled vs P-CL B=N: 0/20 ô thấp hơn có ý nghĩa (cả hai đều ≈ 0; chênh lệch
  lớn nhất +0.0001). Không thể phân biệt "bằng" với "không đủ độ phân giải".
- **H2: KHÔNG BỊ BÁC BỎ, nhưng cũng KHÔNG được ủng hộ**: thí nghiệm theo thiết kế
  không đủ năng lực kiểm định (ii) và gần như không kiểm (i), (iii). Chỉ kết luận được
  rằng coupling rất nhỏ (β=0.01) đã tương đương batch B ≥ 4–60, tức coupling cực kỳ hiệu quả
  trong việc chặn lock-in, không phụ thuộc vào việc B_eff có đúng là cơ chế duy nhất.

## Phân tích thăm dò (ngoài kế hoạch, đánh dấu rõ)
Hiệu chuẩn lại bằng t90 (`--metric t90`), vì t90 còn thay đổi ở B lớn hơn F_lock. Cảnh báo:
t90 của đường chuẩn bão hoà ở B ≈ 64–128 và các ô kiểm duyệt ở T; (iii) không áp dụng.
B_eff(t90) có giá trị: α=0.2: β=0.01 → 8.5 [8.0, 8.9], β=0.05 → 28 [26, 30], β=0.2 → 213
[100, ≥256], β≥0.5 → ≥256; α=0.1: β=0.01 → 11.9 [11.1, 12.7], β=0.05 → 47 [31, 74], β≥0.2
→ ≥256; α=0.05: β=0.01 → 15.5 [13.7, 21.5], β≥0.05 → ≥256; α=0.02: β=0.01 → 31 [23, 219].
Đơn điệu theo β, bão hoà ở ≈ 256 (≥ N=200). Với β/α=0.5, α=0.02 (31) và α=0.1 (47) cách
nhau 0.61 bậc hai: nhất quán (dự đoán ii), nhưng chỉ 1/5 cặp có thông tin, và B_eff ở
β/α nhỏ **không** khớp theo β/α giữa α=0.05 (β/α=0.2 → 15.5) và α=0.2 (β/α=0.25 → 28), mà
cần kiểm chính thức; không kết luận.

## Lưu ý và kết quả bất ngờ
1. **Bão hoà F_lock**: coupling bất kỳ β ≥ 0.01 đã đưa lock-in về 0, nên chỉ số chính của H2
   không đo được B_eff. Muốn kiểm (ii) cần β nhỏ hơn (ví dụ 0.001–0.005) hoặc α lớn, hoặc
   chỉ số nhạy hơn với B lớn. Đây là hạn chế thiết kế, chưa chạy vì ngoài kế hoạch.
2. F_undecided ở ô coupled không nhỏ (đến 0.28 tại α=0.2, β=0.01; ~0.04–0.13 ở các ô
   khác): coupling đổi lock-in thành "chưa quyết định ở thời điểm T", không thuần là lợi.
3. B_eff suy từ F_lock là chỉ số gián tiếp; t90 của quần thể coupled còn phụ thuộc cơ
   chế đồng thuận, không chỉ giảm phương sai, nên B_eff(t90) khó diễn giải thuần "batch".
4. Một seed duy nhất (seed 0); bootstrap theo run; CI bootstrap hai tầng dùng 5000 lần.
   Chưa chạy độ nhạy θ ∈ {0.9, 0.95}, N ∈ {50, 1000} của mục 4 kế hoạch.
