# Bước 4c2 — E2d: H2 ở vùng β nhỏ (KHÁM PHÁ / NGOÀI KẾ HOẠCH)

Cấu hình: `configs/experiments/e2d_small_beta.yaml` (12 ô: α ∈ {0.05, 0.1, 0.2} ×
β ∈ {0.0005, 0.001, 0.002, 0.005}, N=200), `e2d_calibration_fine.yaml` (15 ô P-CL với
B ∈ {3, 5, 6, 10, 12}), `e2d_sensitivity.yaml` (38 ô độ nhạy). Phân tích:
`scripts/analyze_e2d.py` (dùng lại hàm của `analyze_e2.py`, không sửa file đó) →
`results/e2d_small_beta/analysis.{md,json}`, `figures/`, `results/e2d_sensitivity/analysis.md`.
Seed 0, gap 0.1, evenly spaced, 200 run, τ = α·t = 150, bootstrap hai tầng 5000 lần.

**Vì sao làm:** E2 (04c) không quyết được H2 vì mọi ô β ≥ 0.01 có F_lock = 0 nên B_eff chỉ
có cận dưới. E2d dò vùng β nhỏ, nơi F_lock còn tín hiệu. Đây **không** thuộc kế hoạch gốc;
luật quyết định được chốt trong phần `description` của YAML *trước khi chạy*:
- (i) bác bỏ nếu có cặp β kề nhau (cùng α, tính cả β=0 và β=0.01 lấy từ e2b) mà B_eff giảm có
  ý nghĩa (P > 0.975);
- (ii) bác bỏ nếu có cặp ô cùng β/α chính xác mà khoảng log2 B_eff cách nhau > 1 bậc hai;
- (iii) bác bỏ nếu F_lock coupled thấp hơn có ý nghĩa so với P-CL(B=N=200), hoặc B_eff (điểm
  ước lượng, đã chốt) vượt N;
- "ỦNG HỘ" (mạnh hơn "không bị bác bỏ") chỉ khi không bị bác bỏ **và** ≥ 8/12 ô mới có B_eff
  xác định (không phải cận) **và** ≥ 4 cặp cùng β/α có thông tin, tất cả nhất quán.

Đường chuẩn = e2a ∪ e2d_calibration_fine (B = 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, …, 256), nội suy
log2 B sau PAVA. Ô β=0 và β=0.01 lấy lại từ e2b (cùng cấu hình, cùng hash) thay vì chạy lại.
α=0.02 không dò (F_lock(B=1) chỉ 0.114, ít tín hiệu).

## Kết quả: B_eff theo ô

| α | β | β/α | F_lock | B_eff | CI 95% |
|---|---|---|---|---|---|
| 0.05 | 0.0005 | 0.01 | 0.0127 | 4.94 | [4.76, 5.29] |
| 0.05 | 0.001 | 0.02 | 0.0001 | 9.56 | [7.94, 9.94] |
| 0.05 | 0.002 | 0.04 | 0 | ≥10 | [8, ≥10] |
| 0.05 | 0.005 | 0.1 | 0 | ≥10 | [8, ≥10] |
| 0.05 | 0.01 (e2b) | 0.2 | 0 | ≥10 | [8, ≥10] |
| 0.1 | 0.0005 | 0.005 | 0.2378 | 3.13 | [2.96, 3.27] |
| 0.1 | 0.001 | 0.01 | 0.0997 | 5.09 | [4.91, 5.30] |
| 0.1 | 0.002 | 0.02 | 0.0106 | 10.9 | [10.1, 11.4] |
| 0.1 | 0.005 | 0.05 | 0 | ≥32 | [32, ≥32] |
| 0.1 | 0.01 (e2b) | 0.1 | 0 | ≥32 | [32, ≥32] |
| 0.2 | 0.0005 | 0.0025 | 0.5649 | 2.12 | [1.96, 2.25] |
| 0.2 | 0.001 | 0.005 | 0.4482 | 3.37 | [3.23, 3.50] |
| 0.2 | 0.002 | 0.01 | 0.2874 | 5.43 | [5.22, 5.64] |
| 0.2 | 0.005 | 0.025 | 0.0311 | 15.7 | [15.0, 17.4] |
| 0.2 | 0.01 (e2b) | 0.05 | 0.0001 | 60.8 | [42.2, ≥64] |

Sanity: β=0 cho B_eff ≈ 1 ở cả ba α. 9/12 ô mới có B_eff xác định; 3 ô còn lại (α=0.05 với
β=0.002, 0.005; α=0.1 với β=0.005) vẫn bão hoà F_lock=0 (đường chuẩn α=0.05 chạm 0 ở B=10,
α=0.1 ở B=32). Đường chuẩn mịn hơn không có tăng đáng kể giữa các B kề nhau.

## Phán quyết theo luật đã chốt
- **(i)** 0/15 cặp kề nhau giảm có ý nghĩa (P(giảm) lớn nhất 0.116, ở các cặp đều là cận bão hoà).
  Không bị bác bỏ. Khác E2, nay phần lớn là B_eff xác định nên kiểm này có thông tin
  (tăng rõ trong β ở mọi α khi chưa bão hoà).
- **(ii)** 7 cặp cùng β/α; 5 có thông tin, **cả 5 nhất quán**, khoảng cách log2 B_eff 0.04–0.18
  bậc (ngưỡng 1): β/α=0.005 (α=0.1 vs 0.2): 0.11; β/α=0.01: 0.04 / 0.14 / 0.09 (ba cặp trong
  ba α); β/α=0.02 (α=0.05 vs 0.1): 0.18. 2 cặp (β/α=0.05, 0.1) không thông tin (cận dưới).
  Không bị bác bỏ.
- **(iii)** 0/15 ô thấp hơn P-CL(B=200) có ý nghĩa; mọi ô β ≤ 0.005 ở α=0.1, 0.2 và β=0.0005 ở
  α=0.05 *cao hơn* rõ rệt (đúng dự đoán B_eff < N); 0 ô có B_eff vượt N.
  Không bị bác bỏ. Cảnh báo: các ô F_lock=0 vẫn không phân biệt được "= P-CL(N)" với "thiếu độ
  phân giải" như đã nêu ở 04c.
- **H2: ỦNG HỘ theo luật đã chốt** (9/12 ≥ 8, 5 cặp có thông tin ≥ 4, tất cả nhất quán). Đây
  là lần đầu có bằng chứng dương cho (ii) (E2: 0/5 cặp). Phạm vi: **chỉ** vùng B_eff ≈ 2–11
  (α=0.2 tới ≈ 16), β/α ≤ 0.04; chưa kiểm được vùng bão hoà (B_eff → N).

## Phân tích thăm dò (không có phán quyết)
- Hồi quy ln(B_eff − 1) ~ ln(β/α) trên 10 ô xác định và > 1: **độ dốc 1.24, CI [1.06, 1.28]**
  (lý thuyết "B_eff − 1 ∝ β/α" dự đoán 1). CI loại trừ 1 nhưng chỉ vừa phải: độ dốc cục bộ
  ≈ 0.9–1.0 ở β/α nhỏ và tăng dần (≈1.3) khi B_eff lớn hơn. Thêm số hạng ln α: hệ số
  **0.31 [0.17, 0.38]**, loại trừ 0, tức đường theo β/α chưa trùng hoàn toàn ngoài dải
  β/α chung (phần dư nhỏ, 0.34 bậc ở so sánh nội suy xấu nhất; trung vị 0.14). Hạn chế: bootstrap
  bỏ ô nào rơi vào cận ở bản sao đó nên độ dốc bootstrap lệch xuống (điểm 1.24 sát cận trên CI).
  Kết luận thận trọng: "B_eff − 1 xấp xỉ tuyến tính theo β/α ở β/α nhỏ, hệ số ≈ 400–450
  (α=0.2: 450, α=0.1: 410–430, α=0.05: 400–430), lệch siêu tuyến tính nhẹ về sau"; chưa khẳng
  định luật lũy thừa chính xác.
- So sánh nội suy chéo α (7 cặp tại β/α chung, gap tối đa 0.34 bậc): trùng đường.

## Độ nhạy (α=0.1; `results/e2d_sensitivity/analysis.md`)
| β | θ=0.98 (N=200) | θ=0.95 | θ=0.9 | N=50 | N=1000 |
|---|---|---|---|---|---|
| 0.001 | 5.09 | 4.73 | 4.38 | 4.98 | 5.11 |
| 0.002 | 10.9 | 8.4 | 7.47 | 10.4 | 11.1 |
| 0.005 | ≥32 | 29.9 | 17.1 | ≥32 | ≥32 |
| 0.01 | ≥32 | ≥32 | ≥32 | ≥32 | ≥32 |

- **B_eff không phụ thuộc N** (N=50, 200, 1000 trùng nhau trong CI): hệ số ≈ 420 *không* tỉ lệ
  với N, nên giả thuyết "B_eff − 1 ≈ 2N·β/α" bị loại; B_eff là hằng số của cơ chế
  imitation, không phải số agent.
- **B_eff phụ thuộc θ**: θ thấp hơn cho B_eff nhỏ hơn (θ=0.9: 7.5 so với 10.9 ở β=0.002, tức
  0.54 bậc; ở β=0.005 là 17 so với ≥32). Cùng xu hướng, nhưng giá trị tuyệt đối B_eff phụ thuộc
  định nghĩa "khoá"; kết luận (i)/(ii) không đổi trong dải thử (ô tại θ=0.9, 0.95 vẫn tăng đơn
  điệu theo β). Chưa chạy (ii) chính thức cho θ khác vì chỉ một α.
- N=50 không kiểm được (iii) (B_eff ≥ 32 < 50 ở mọi ô bão hoà).

## Lưu ý, hạn chế, kết quả âm
1. Độ phân giải đường chuẩn ở B nhỏ chỉ là số nguyên: B_eff ∈ (1, 2) (α=0.2, β=0.0005 cho 2.12)
   nội suy tuyến tính theo log2 B giữa B=1 và 2 nên thô; không thể thêm B không nguyên.
2. Bão hoà vẫn chặn 3/12 ô (α=0.05 đặc biệt: đường chuẩn chạm 0 ở B=10, nên dải B_eff xác
   định hẹp, chỉ β=0.0005, 0.001). Muốn lấp, cần chỉ số khác (t90) hoặc α lớn hơn / β nhỏ hơn
   nữa, nhưng ở β=0.0005 α=0.05 đã thấy F_undecided tới 0.29: coupling nhỏ đẩy lock-in sang
   "chưa quyết định" (F_undec 0.1–0.36 ở các ô), nên giảm F_lock không có nghĩa nhanh hơn.
3. "B_eff" ở đây là tương đương theo F_lock; t90 của quần thể coupled không khớp P-CL (ví dụ
   α=0.1, β=0.001: t90 chạm trần 1500 = T). Không diễn giải B_eff như cơ chế duy nhất.
4. Một seed; (ii) kiểm trên dải B_eff hẹp (≈ 2–11 → tối đa ~3.5 bậc hai), và khoảng cách nhỏ
   nhưng không phải 0: dải tin cậy các cặp rất hẹp (CI hẹp vì 200 run × 200 agent), nên ngưỡng
   1 bậc là dễ qua; chưa thử ngưỡng chặt hơn.
5. Mã/meta: cấu hình đã commit trước khi chạy, nhưng `git_dirty=true` trong meta.json do thư
   mục kết quả và `scripts/analyze_e2d.py` chưa theo dõi lúc chạy; mã `src/` không đổi, 59 test
   xanh, hash cấu hình cũ không đổi.
6. Phân tích cho ô β>0 ở độ nhạy θ/N không có bước kiểm (ii)/(iii) chính thức; chỉ B_eff.
