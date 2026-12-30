# Bước 4e (phần 2) — Tinh chỉnh và đánh giá hai ý tưởng heuristic: Hu1, Hu2

Phạm vi: **chỉ Hu1 (β annealing) và Hu2 (sàn xác suất ε)**; Ac1/Ac2 do agent khác làm.
Mã: `scripts/tune_e4.py` (tinh chỉnh), `scripts/make_e4_hu_configs.py` (sinh cấu hình đánh
giá từ kết quả tinh chỉnh), `scripts/analyze_e4_hu.py` (phân tích), `tests/test_e4_hu.py`.
Cấu hình: `configs/experiments/e4_hu_{main,lowbeta,explore}.yaml` (cùng `exp_id: e4_hu`).
Kết quả: `results/e4_hu_tuning/` (**chỉ seed ≥ 10 000**), `results/e4_hu/` (đánh giá seed 0),
`results/e4_hu/analysis_hu.{json,md}`, `results/e4_hu_tuning/tuning_tables.md`.

## Tóm tắt

- **Hu1 bị bác bỏ** theo luật đã chốt ("phải thắng β cố định tốt nhất cùng ngân sách"). Hu1
  (β₀=0.4 hoặc 0.2, τ=0.5T) **chậm hơn một chút** so với β cố định tốt nhất (0.4) ở cả 6 ô
  (Δlog t90 từ +0.004 đến +0.024, CI loại trừ 0 ở cả 6), F_lock bằng nhau (cùng bằng 0). Chỉ khi
  so với β cố định *nhỏ* (0.05) Hu1 mới nhanh hơn (tới −8.6%), nhưng đó không phải đối chứng
  của luật. Ở chế độ β nhỏ (khám phá), Hu1 cũng bị chi phối bởi β cố định cùng β₀.
- **Hu2 bị bác bỏ.** (i) Ở ma trận chính F_lock nền = 0 ở cả 12 ô nên F_lock không thể giảm
  (luật "F_lock không giảm" áp ngay); (ii) quan trọng hơn, sàn ε **không** chỉ "chậm nhẹ" như dự
  đoán: ngay ε=1e-4 t90 tăng +53% đến +120% (α=0.1: +53–67%; α=0.05: gấp ≈2.2 lần, 100% run bị
  kiểm duyệt ở T nên đó chỉ là cận dưới) ở **cả 12/12 ô** — vượt ngưỡng 15%; (iii) ở chế độ β nhỏ
  (có headroom F_lock) F_lock *có* giảm có ý nghĩa ở 5/5 ô có headroom, nhưng đi kèm F_ok sụp
  (ví dụ near one β=0.0005: 0.640 → 0.340; near zero: 0.9 → 0.0) và p_opt cuối **giảm** ở mọi ô:
  mức giảm F_lock phần lớn là **hiệu ứng phân loại** (không agent nào vượt θ=0.98), không phải
  thoát lock-in thật.
- Không có ô nào (2 ý tưởng × 3 môi trường) đạt "cải thiện"; mọi p thô nằm trong
  `analysis_hu.json` để Holm gộp 5 ý tưởng × 3 môi trường sau này.

## 1. Giao thức và những gì chốt trước

Theo docs/03 §3–4 và docs/04e1 §5–6, **chốt trước khi có dữ liệu đánh giá** (mã phân tích
được commit trước khi chạy đánh giá; thứ tự commit trong `git log`):

1. Tinh chỉnh trên seed 10000, 10001 (R=50, N=200, T=⌈150/α⌉), `tune_e4.py` từ chối seed < 10000
   ở mọi cửa vào. Luật chọn của 04e1: trong các điểm có F_lock ≤ F_lock(đối chứng)+0.03 chọn t90
   nhỏ nhất; không có thì chọn F_lock nhỏ nhất. Tinh chỉnh **theo từng ô** (một trong hai lựa
   chọn mà 04e1 cho phép): Hu1 theo (α, môi trường) — 6 ô; Hu2 theo (α, β, môi trường) — 12 ô.
2. Hu1: lưới τ_frac ∈ {0.2, 0.5} × β₀ ∈ {0.2, 0.4}; đối chứng = **β cố định tốt nhất** trong
   {0.05, 0.2, 0.4} cùng horizon (cùng T = cùng ngân sách tính toán), chọn bằng chính luật trên.
   Hu2: ε ∈ {1e-4, 1e-3} (chính).
3. Đánh giá seed 0 (R=200, N=200), ma trận α ∈ {0.05, 0.1} × β ∈ {0.05, 0.2} × 3 môi trường,
   horizon_c=150, ghép cặp CRN với baseline cùng ô. Ô baseline `success` β hằng **trùng hash**
   với ô trong `results/e3_success_signal` nên được dùng lại (đã kiểm: cả 18 baseline hằng β∈
   {0.05, 0.2} tìm thấy theo hash; `analyze_e4_hu.py` báo lỗi nếu thiếu). Riêng baseline β=0.4
   (xem mục 2.1) là ô mới (6 ô).
4. Thống kê (xem docstring `analyze_e4_hu.py`): Δ = ý tưởng − baseline theo run; xấp xỉ chuẩn
   cho p một phía, CI bootstrap 2000 lần; không-kém-hơn F_lock ≤ +0.03; dung sai t90 (luật bác
   Hu2) Δlog t90 ≤ log 1.15; ngưỡng hiệu ứng "cải thiện": F_lock giảm (CI loại trừ 0) và/hoặc
   t90 giảm ≥ 5% (**5% là lựa chọn của chúng tôi**, docs/03 không nêu số cho Hu1/Hu2). t90 bị
   kiểm duyệt phải; nếu > 5% run kiểm duyệt ở một nhánh thì kiểm định t90 của ô "không đánh giá
   được" và vào p tổng hợp với giá trị 1 (bảo thủ); với luật bác Hu2 ta vẫn dùng cận dưới
   (kiểm duyệt đặt = T) khi nhánh baseline gần như không kiểm duyệt.
   - Hu1 "cải thiện" = cải thiện Pareto so với β cố định tốt nhất: (F_lock giảm và t90 trong
     dung sai) hoặc (t90 giảm ≥ 5% và F_lock không kém hơn). Hu2 "ủng hộ" = F_lock giảm và t90
     trong dung sai.
   - p cấp (ý tưởng, môi trường) = max của p các ô (α, β) trong môi trường đó (hợp–giao), vì
     "cải thiện" phải đúng ở mọi ô.
5. **Holm**: gia đình trong từng (tập, ý tưởng) có kích thước 3 (3 môi trường); thêm Holm
   trên cả 6 cặp (ý tưởng, môi trường) của ma trận chính (kích thước 6). Phân tích gộp cuối cùng
   sẽ dùng 15 cặp (5 ý tưởng × 3 môi trường) từ p thô `aggregate[].p_improve` (tập `main`).

## 2. Tinh chỉnh (seed ≥ 10 000)

Bảng đầy đủ mọi cấu hình: `results/e4_hu_tuning/tuning_tables.md` (JSON gốc cùng thư mục).

### 2.1 Hu1 (ma trận chính)

| môi trường | α | Hu1 chọn | t90 / F_lock Hu1 | β cố định tốt nhất | t90 / F_lock | Hu1 thắng? |
|---|---|---|---|---|---|---|
| near zero | 0.1 | τ=0.5T, β₀=0.4 | 677 / 0.0000 | 0.4 | 671 / 0.0000 | không |
| evenly spaced | 0.1 | τ=0.5T, β₀=0.4 | 665 / 0.0000 | 0.4 | 659 / 0.0000 | không |
| near one | 0.1 | τ=0.5T, β₀=0.4 | 671 / 0.0000 | 0.4 | 651 / 0.0000 | không |
| near zero | 0.05 | τ=0.5T, β₀=0.4 | 1365 / 0.0000 | 0.4 | 1365 / 0.0000 | hòa |
| evenly spaced | 0.05 | τ=0.5T, β₀=0.2 | 1358 / 0.0000 | 0.4 | 1348 / 0.0000 | không |
| near one | 0.05 | τ=0.5T, β₀=0.4 | 1341 / 0.0000 | 0.4 | 1337 / 0.0000 | không |

Luật chọn luôn rơi về "t90 nhỏ nhất" vì F_lock = 0 ở mọi điểm (floor effect của E3).
**Lệch kế hoạch đã ghi (vòng 1 → vòng 2):** vòng tinh chỉnh đầu dùng β cố định ∈ {0.05, 0.2}
làm đối chứng; Hu1 với β₀=0.4 "thắng" β=0.2 chỉ vì có nhiều ghép nối hơn. Đó là so sánh không
công bằng (lưới β₀ chứa 0.4 mà tập β cố định thì không), nên **trước khi đánh giá** chúng tôi
thêm β=0.4 vào tập đối chứng và chạy lại tinh chỉnh Hu1 (kết quả vòng 1 lưu ở
`results/e4_hu_tuning/hu1_firstpass_const2.json.txt`). Quyết định này được đưa ra khi mới thấy
dữ liệu *tinh chỉnh* (seed ≥ 10 000), chưa thấy dữ liệu đánh giá.

### 2.2 Hu2 (ma trận chính)

Với cả 12 ô, ε=1e-4 được chọn (F_lock = 0 cho cả hai ε nên luật rơi về t90 nhỏ nhất). Ví dụ
α=0.1, β=0.2, evenly spaced: t90 = 1056 (ε=1e-4), 1500 = T bị kiểm duyệt (ε=1e-3), so với 671
(baseline). **Ở tinh chỉnh đã thấy rằng cả hai ε đều làm t90 chậm hẳn so với baseline**, nên
tiên đoán "chậm nhẹ" của docs/03 đã sai trước khi đánh giá.

### 2.3 Các tinh chỉnh khám phá, ngoài kế hoạch

| tập | lưới | chọn | ghi chú |
|---|---|---|---|
| Hu1, β nhỏ (α=0.1, horizon_c=300) | β₀ ∈ {0.005, 0.01, 0.02} × τ ∈ {0.2, 0.5}; đối chứng β cố định ∈ {0.0005, 0.001, 0.002, 0.005, 0.01, 0.02} | τ=0.5T, β₀=0.02 ở cả 3 môi trường | β cố định 0.02 nhanh hơn (t90 745–794 vs 760–832) |
| Hu2, β nhỏ (β ∈ {0.0005, 0.001, 0.002}) | ε ∈ {1e-4, 1e-3} | ε=1e-4 ở mọi ô | F_lock giảm nhưng chậm hẳn |
| Hu2x (ε=1e-2, θ=0.9) | ε=1e-2 | — | ε=1e-2 chặn p_opt ≤ 0.91 < 0.98 ⇒ F_lock=F_ok=0 cơ học; ép θ=0.9 cho cả baseline cùng ô |
| Hu2s (ε ∈ {1e-5, 1e-6}), chỉ β nhỏ | thêm **sau khi thấy** ε ≥ 1e-4 làm t90 đình trệ | ε=1e-6 (8/9 ô), 1e-5 (1/9) | |

Lý do chọn vùng β nhỏ: E3 cho F_lock ≈ 0 ở β ≥ 0.05 (không có headroom), pilot ở seed 10000
(R=50) cho F_lock ≈ 0.05–0.33 ở α=0.1, β=0.0005, 0.001–0.002 vẫn còn tín hiệu.

## 3. Đánh giá (seed 0, R=200, N=200)

Mọi ô: `results/e4_hu/<tên>__<hash8>/`; bảng gốc ở `analysis_hu.md`. Tất cả cặp CRN dùng 200 run.

### 3.1 Hu1, ma trận chính (so với β cố định tốt nhất = 0.4)

| môi trường | α | β₀, τ | hằng số tốt nhất | t90 Hu1 / hằng | Δlog t90 [CI95%] | F_lock Hu1 / hằng | p_improve |
|---|---|---|---|---|---|---|---|
| evenly spaced | 0.05 | 0.2, 0.5T | 0.4 | 1372 / 1344 | +0.022 [+0.013, +0.030] | 0.000 / 0.000 | 0.5 |
| evenly spaced | 0.1 | 0.4, 0.5T | 0.4 | 673 / 659 | +0.024 [+0.014, +0.034] | 0.000 / 0.000 | 0.5 |
| near one | 0.05 | 0.4, 0.5T | 0.4 | 1357 / 1340 | +0.013 [+0.007, +0.020] | 0.000 / 0.000 | 0.5 |
| near one | 0.1 | 0.4, 0.5T | 0.4 | 670 / 655 | +0.022 [+0.012, +0.033] | 0.000 / 0.000 | 0.5 |
| near zero | 0.05 | 0.4, 0.5T | 0.4 | 1370 / 1366 | +0.004 [+0.001, +0.006] | 0.000 / 0.000 | 0.5 |
| near zero | 0.1 | 0.4, 0.5T | 0.4 | 680 / 673 | +0.011 [+0.006, +0.015] | 0.000 / 0.000 | 0.5 |

Kèm so sánh phụ (không thuộc luật bác): Hu1 vs β cố định 0.05 nhanh hơn 0.5–8.6% (CI loại trừ 0 ở
vài ô, ví dụ near one α=0.1: Δlog t90=−0.086), vs 0.2: Δlog t90 từ −0.015 đến +0.004 (nhiều ô CI chạm 0);
tức Hu1 nằm *giữa* các β cố định, không vượt qua cái tốt nhất. F_lock = 0.000 ở mọi ô, mọi
nhánh ⇒ **không có headroom F_lock**; so sánh chỉ còn ở t90. Kiểm duyệt = 0%.

**Phán quyết Hu1 (ma trận chính): BÁC BỎ**: không có (môi trường) nào cải thiện Pareto
(p_improve cấp môi trường = 0.5 sau Holm → 1; Δlog t90 > 0 ở mọi ô).

### 3.2 Hu2, ma trận chính

| môi trường | α | β | eps | F_lock Hu2 / nền | ΔF_lock [CI95%] | F_ok Hu2 / nền | F_undec Hu2 / nền | p_opt cuối Hu2 / nền | t90 Hu2 / nền | Δlog t90 | kiểm duyệt Hu2 / nền | p_F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evenly spaced | 0.05 | 0.05 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.922 | 1.000 / 0.078 | 0.831 / 0.993 | 3000 / 1380 | +0.781 | 1.00 / 0.00 | 0.5 |
| evenly spaced | 0.05 | 0.2 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.952 | 1.000 / 0.048 | 0.833 / 0.993 | 3000 / 1367 | +0.790 | 1.00 / 0.00 | 0.5 |
| evenly spaced | 0.1 | 0.05 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.922 | 1.000 / 0.078 | 0.906 / 0.992 | 1167 / 721 | +0.475 | 0.10 / 0.00 | 0.5 |
| evenly spaced | 0.1 | 0.2 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.946 | 1.000 / 0.054 | 0.910 / 0.994 | 1064 / 682 | +0.440 | 0.04 / 0.00 | 0.5 |
| near one | 0.05 | 0.05 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.922 | 1.000 / 0.078 | 0.830 / 0.993 | 3000 / 1383 | +0.782 | 1.00 / 0.00 | 0.5 |
| near one | 0.05 | 0.2 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.942 | 1.000 / 0.058 | 0.833 / 0.993 | 3000 / 1369 | +0.792 | 1.00 / 0.00 | 0.5 |
| near one | 0.1 | 0.05 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.002 / 0.927 | 0.998 / 0.073 | 0.905 / 0.992 | 1130 / 729 | +0.436 | 0.09 / 0.00 | 0.5 |
| near one | 0.1 | 0.2 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.949 | 1.000 / 0.051 | 0.910 / 0.995 | 1049 / 679 | +0.427 | 0.06 / 0.00 | 0.5 |
| near zero | 0.05 | 0.05 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.933 | 1.000 / 0.067 | 0.831 / 0.993 | 3000 / 1388 | +0.772 | 1.00 / 0.00 | 0.5 |
| near zero | 0.05 | 0.2 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.969 | 1.000 / 0.031 | 0.832 / 0.994 | 3000 / 1374 | +0.783 | 1.00 / 0.00 | 0.5 |
| near zero | 0.1 | 0.05 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.909 | 1.000 / 0.091 | 0.908 / 0.992 | 1185 / 709 | +0.510 | 0.04 / 0.00 | 0.5 |
| near zero | 0.1 | 0.2 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.950 | 1.000 / 0.050 | 0.911 / 0.994 | 1135 / 682 | +0.505 | 0.02 / 0.00 | 0.5 |

F_lock baseline = 0 ở cả 12 ô ⇒ không có headroom; sàn ε=1e-4 đẩy mọi agent vào trạng thái
"chưa quyết định" (F_undec ≈ 1, F_ok ≈ 0) vì p_opt cuối chỉ đạt 0.83–0.91 < θ=0.98. Nguyên nhân là
**cân bằng động** chứ không phải cận trên: mỗi bước sàn kéo π về đều với hệ số Aε=10⁻³, trong khi
lực học gần bão hòa chỉ cỡ α·gap·(1−p)·p ≈ 10⁻³ (α=0.1, gap 0.1; ước lượng bậc độ lớn, chưa kiểm bằng giải tích) ⇒ cân bằng ở 1−p ≈ 0.1–0.17.
Cận "1−(A−1)ε = 0.9991" của docs/04e1 là cận trên chứ không phải điểm tới. t90 tăng Δlog 0.43–0.51
(α=0.1) và 0.77–0.79 (α=0.05, 100% kiểm duyệt ⇒ cận dưới).

**Phán quyết Hu2 (ma trận chính): BÁC BỎ** (F_lock không thể giảm vì nền = 0; t90 > +15% ở 12/12 ô).

### 3.3 Chế độ β nhỏ (KHÁM PHÁ, ngoài kế hoạch; α=0.1, horizon_c=300)

Thêm vì ma trận chính không có headroom F_lock. Baseline mới (cùng seed 0, tính trong
`e4_hu`).

Hu1 (so với β cố định tốt nhất = 0.02):

| môi trường | α | β₀, τ | hằng số tốt nhất | t90 Hu1 / hằng | Δlog t90 [CI95%] | F_lock Hu1 / hằng | p_improve |
|---|---|---|---|---|---|---|---|
| evenly spaced | 0.1 | 0.02, 0.5T | 0.02 | 826 / 792 | +0.041 [+0.032, +0.050] | 0.000 / 0.000 | 0.5 |
| near one | 0.1 | 0.02, 0.5T | 0.02 | 877 / 826 | +0.061 [+0.047, +0.076] | 0.000 / 0.000 | 0.5 |
| near zero | 0.1 | 0.02, 0.5T | 0.02 | 766 / 749 | +0.021 [+0.017, +0.025] | 0.000 / 0.000 | 0.5 |

Hu2 (ε=1e-4), nền = `success` β hằng cùng ô:

| môi trường | α | β | eps | F_lock Hu2 / nền | ΔF_lock [CI95%] | F_ok Hu2 / nền | F_undec Hu2 / nền | p_opt cuối Hu2 / nền | t90 Hu2 / nền | Δlog t90 | kiểm duyệt Hu2 / nền | p_F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evenly spaced | 0.1 | 0.0005 | 0.0001 | 0.031 / 0.125 | -0.094 [-0.099, -0.090] | 0.292 / 0.724 | 0.677 / 0.151 | 0.734 / 0.802 | 3000 / 2999 | +0.000 | 1.00 / 0.98 | 0 |
| evenly spaced | 0.1 | 0.001 | 0.0001 | 0.000 / 0.026 | -0.026 [-0.028, -0.024] | 0.310 / 0.851 | 0.690 / 0.122 | 0.810 / 0.922 | 3000 / 2616 | +0.144 | 1.00 / 0.18 | 0 |
| evenly spaced | 0.1 | 0.002 | 0.0001 | 0.000 / 0.001 | -0.001 [-0.001, -0.000] | 0.314 / 0.947 | 0.686 / 0.052 | 0.861 / 0.981 | 2967 / 1686 | +0.572 | 0.91 / 0.01 | 2.6e-07 |
| near one | 0.1 | 0.0005 | 0.0001 | 0.101 / 0.206 | -0.105 [-0.111, -0.099] | 0.340 / 0.640 | 0.558 / 0.154 | 0.641 / 0.715 | 3000 / 3000 | +0.000 | 1.00 / 1.00 | 0 |
| near one | 0.1 | 0.001 | 0.0001 | 0.026 / 0.063 | -0.037 [-0.040, -0.033] | 0.373 / 0.792 | 0.601 / 0.145 | 0.737 / 0.872 | 3000 / 2891 | +0.040 | 1.00 / 0.67 | 0 |
| near one | 0.1 | 0.002 | 0.0001 | 0.000 / 0.003 | -0.003 [-0.004, -0.002] | 0.403 / 0.918 | 0.597 / 0.079 | 0.823 / 0.965 | 2995 / 2040 | +0.396 | 0.99 / 0.01 | 0 |
| near zero | 0.1 | 0.0005 | 0.0001 | 0.000 / 0.020 | -0.020 [-0.021, -0.018] | 0.000 / 0.900 | 1.000 / 0.081 | 0.879 / 0.949 | 2989 / 2049 | +0.388 | 0.93 / 0.01 | 0 |
| near zero | 0.1 | 0.001 | 0.0001 | 0.000 / 0.001 | -0.001 [-0.002, -0.001] | 0.000 / 0.957 | 1.000 / 0.041 | 0.896 / 0.986 | 2757 / 1491 | +0.615 | 0.35 / 0.00 | 4.4e-15 |
| near zero | 0.1 | 0.002 | 0.0001 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.987 | 1.000 / 0.013 | 0.905 / 0.998 | 2157 / 1169 | +0.607 | 0.01 / 0.00 | 0.5 |

- **Hu1**: lại bị β cố định cùng β₀ (0.02) vượt: chậm hơn 2–6%, F_lock = 0 cả hai.
- **Hu2**: F_lock giảm có ý nghĩa ở mọi ô có headroom (5/5), nhưng (a) F_ok giảm > 5 điểm ở
  9/9 ô, (b) p_opt cuối giảm ở 9/9 ô (cùng chiều với ΔF_ok), (c) t90 tăng > 15% ở 5/9 ô
  (vài ô kiểm duyệt gần như hoàn toàn nên chỉ là cận dưới). Nghĩa là sàn làm *tệ đi* thành tích
  mà F_lock đo; "F_lock giảm" là do ngưỡng θ=0.98 không còn đạt được nữa. **BÁC BỎ.**

### 3.4 Khám phá thêm: ε ngoài lưới chính

- **Hu2s (ε=1e-5/1e-6, β nhỏ):** gần như không đổi so với nền (ΔF_lock ≤ 0.011, Δlog t90 ≤
  0.005): sàn đủ nhỏ để không làm hại cũng không cứu được lock-in trong T bước. Tức không có ε
  nào trong các giá trị đã thử vừa tránh được lock-in vừa giữ t90.
| môi trường | α | β | eps | F_lock Hu2 / nền | ΔF_lock [CI95%] | F_ok Hu2 / nền | F_undec Hu2 / nền | p_opt cuối Hu2 / nền | t90 Hu2 / nền | Δlog t90 | kiểm duyệt Hu2 / nền | p_F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evenly spaced | 0.1 | 0.0005 | 1e-06 | 0.125 / 0.125 | -0.001 [-0.002, +0.000] | 0.720 / 0.724 | 0.156 / 0.151 | 0.802 / 0.802 | 2999 / 2999 | +0.000 | 0.99 / 0.98 | 0.11 |
| evenly spaced | 0.1 | 0.001 | 1e-06 | 0.026 / 0.026 | +0.000 [-0.001, +0.001] | 0.845 / 0.851 | 0.129 / 0.122 | 0.921 / 0.922 | 2621 / 2616 | +0.002 | 0.16 / 0.18 | 0.56 |
| evenly spaced | 0.1 | 0.002 | 1e-06 | 0.001 / 0.001 | -0.000 [-0.000, +0.000] | 0.939 / 0.947 | 0.060 / 0.052 | 0.980 / 0.981 | 1694 / 1686 | +0.005 | 0.00 / 0.01 | 0.047 |
| near one | 0.1 | 0.0005 | 1e-05 | 0.196 / 0.206 | -0.011 [-0.015, -0.007] | 0.608 / 0.640 | 0.196 / 0.154 | 0.707 / 0.715 | 3000 / 3000 | +0.000 | 1.00 / 1.00 | 5.2e-09 |
| near one | 0.1 | 0.001 | 1e-06 | 0.062 / 0.063 | -0.000 [-0.002, +0.001] | 0.789 / 0.792 | 0.148 / 0.145 | 0.872 / 0.872 | 2896 / 2891 | +0.002 | 0.67 / 0.67 | 0.27 |
| near one | 0.1 | 0.002 | 1e-06 | 0.003 / 0.003 | +0.000 [-0.000, +0.000] | 0.911 / 0.918 | 0.086 / 0.079 | 0.963 / 0.965 | 2040 / 2040 | +0.000 | 0.01 / 0.01 | 0.83 |
| near zero | 0.1 | 0.0005 | 1e-06 | 0.019 / 0.020 | -0.001 [-0.001, -0.000] | 0.894 / 0.900 | 0.087 / 0.081 | 0.949 / 0.949 | 2051 / 2049 | +0.001 | 0.01 / 0.01 | 0.00063 |
| near zero | 0.1 | 0.001 | 1e-06 | 0.001 / 0.001 | -0.000 [-0.000, +0.000] | 0.948 / 0.957 | 0.050 / 0.041 | 0.985 / 0.986 | 1496 / 1491 | +0.003 | 0.00 / 0.00 | 0.13 |
| near zero | 0.1 | 0.002 | 1e-06 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.979 / 0.987 | 0.021 / 0.013 | 0.997 / 0.998 | 1174 / 1169 | +0.005 | 0.00 / 0.00 | 0.5 |
- **Hu2x (ε=1e-2, θ=0.9):** p_opt cuối ≈ 0.114 (gần đều 1/10); mọi agent "chưa quyết định",
  F_lock = 0 cơ học. Chỉ nêu để chứng minh cảnh báo của 04e1 §4(3); không dùng làm bằng chứng.
| môi trường | α | β | eps | F_lock Hu2 / nền | ΔF_lock [CI95%] | F_ok Hu2 / nền | F_undec Hu2 / nền | p_opt cuối Hu2 / nền | t90 Hu2 / nền | Δlog t90 | kiểm duyệt Hu2 / nền | p_F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evenly spaced | 0.1 | 0.0005 | 0.01 | 0.000 / 0.151 | -0.151 [-0.156, -0.147] | 0.000 / 0.757 | 1.000 / 0.091 | 0.114 / 0.802 | 3000 / 2999 | +0.000 | 1.00 / 0.98 | 0 |
| evenly spaced | 0.1 | 0.001 | 0.01 | 0.000 / 0.041 | -0.041 [-0.044, -0.039] | 0.000 / 0.883 | 1.000 / 0.076 | 0.114 / 0.922 | 3000 / 2616 | +0.144 | 1.00 / 0.18 | 0 |
| evenly spaced | 0.1 | 0.002 | 0.01 | 0.000 / 0.005 | -0.005 [-0.006, -0.004] | 0.000 / 0.964 | 1.000 / 0.031 | 0.114 / 0.981 | 3000 / 1686 | +0.585 | 1.00 / 0.01 | 0 |
| evenly spaced | 0.1 | 0.05 | 0.01 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.984 | 1.000 / 0.016 | 0.114 / 0.992 | 1500 / 721 | +0.739 | 1.00 / 0.00 | 0.5 |
| evenly spaced | 0.1 | 0.2 | 0.01 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.998 | 1.000 / 0.002 | 0.114 / 0.994 | 1500 / 682 | +0.797 | 1.00 / 0.00 | 0.5 |
| near one | 0.1 | 0.0005 | 0.01 | 0.000 / 0.235 | -0.235 [-0.242, -0.228] | 0.000 / 0.671 | 1.000 / 0.094 | 0.114 / 0.715 | 3000 / 3000 | +0.000 | 1.00 / 1.00 | 0 |
| near one | 0.1 | 0.001 | 0.01 | 0.000 / 0.085 | -0.085 [-0.090, -0.081] | 0.000 / 0.827 | 1.000 / 0.088 | 0.114 / 0.872 | 3000 / 2891 | +0.040 | 1.00 / 0.67 | 0 |
| near one | 0.1 | 0.002 | 0.01 | 0.000 / 0.013 | -0.013 [-0.015, -0.012] | 0.000 / 0.940 | 1.000 / 0.047 | 0.114 / 0.965 | 3000 / 2040 | +0.398 | 1.00 / 0.01 | 0 |
| near one | 0.1 | 0.05 | 0.01 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.980 | 1.000 / 0.020 | 0.114 / 0.992 | 1500 / 729 | +0.734 | 1.00 / 0.00 | 0.5 |
| near one | 0.1 | 0.2 | 0.01 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.996 | 1.000 / 0.004 | 0.114 / 0.995 | 1500 / 679 | +0.804 | 1.00 / 0.00 | 0.5 |
| near zero | 0.1 | 0.0005 | 0.01 | 0.000 / 0.029 | -0.029 [-0.031, -0.027] | 0.000 / 0.923 | 1.000 / 0.048 | 0.114 / 0.949 | 3000 / 2049 | +0.392 | 1.00 / 0.01 | 0 |
| near zero | 0.1 | 0.001 | 0.01 | 0.000 / 0.003 | -0.003 [-0.004, -0.003] | 0.000 / 0.972 | 1.000 / 0.025 | 0.114 / 0.986 | 3000 / 1491 | +0.705 | 1.00 / 0.00 | 0 |
| near zero | 0.1 | 0.002 | 0.01 | 0.000 / 0.000 | -0.000 [-0.000, +0.000] | 0.000 / 0.993 | 1.000 / 0.007 | 0.114 / 0.998 | 3000 / 1169 | +0.947 | 1.00 / 0.00 | 0.041 |
| near zero | 0.1 | 0.05 | 0.01 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.994 | 1.000 / 0.006 | 0.114 / 0.992 | 1500 / 709 | +0.751 | 1.00 / 0.00 | 0.5 |
| near zero | 0.1 | 0.2 | 0.01 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 / 0.999 | 1.000 / 0.001 | 0.114 / 0.994 | 1500 / 682 | +0.791 | 1.00 / 0.00 | 0.5 |

## 4. Phán quyết theo luật bác bỏ đã chốt

| ý tưởng | luật (docs/03) | kết quả | phán quyết |
|---|---|---|---|
| Hu1 | bác nếu không cải thiện Pareto so với β cố định tốt nhất cùng ngân sách | t90 chậm hơn +0.4% … +2.4% so với β=0.4 (CI loại trừ 0) ở 6/6 ô; F_lock bằng nhau (0) | **BÁC BỎ** |
| Hu2 | bác nếu F_lock không giảm hoặc t90 tăng > 15% | ma trận chính: F_lock không giảm (nền 0) và t90 > +15% ở 12/12 ô; β nhỏ: F_lock giảm nhưng t90 > +15% ở 5/9 ô, F_ok sụp ở 9/9 | **BÁC BỎ** |

p thô theo (ý tưởng, môi trường) (tập `main`, 3 môi trường × 2 ý tưởng = 6): xem
`analysis_hu.json → aggregate`; mọi p_improve ∈ {0.5, 1}, Holm = 1.

## 5. Hạn chế và lưu ý

1. **Tinh chỉnh nhẹ**: 2 seed × R=50; mọi lựa chọn đều có F_lock = 0 nên luật chọn thực chất
   là "t90 nhỏ nhất", và thường chọn tham số làm *ít can thiệp nhất* (ε nhỏ nhất, β₀ lớn nhất).
   Kết luận bác bỏ không phụ thuộc vào phép chọn này (cả ε=1e-3 còn tệ hơn).
2. **Floor effect của F_lock**: là lý do ma trận chính không đủ công suất; phần "β nhỏ" đã được
   gắn nhãn khám phá, α=0.1 một mức duy nhất, thêm horizon_c=300 (khác 150 của kế hoạch).
3. **F_lock dưới sàn ε bị lệch cơ học**: lock-in thật sẽ giữ p_sai ≈ 1−(A−1)ε′ < θ; chúng tôi
   không có độ đo "lock-in" độc lập với θ (cần lưu π cuối để đo p_wrong, chưa làm). F_ok và p_opt
   cuối được báo cáo để kiểm; kết luận Hu2 dựa vào chúng.
4. **Hu1: lưới β₀ ≤ 0.4** và đối chứng β ≤ 0.4; β cố định lớn hơn (0.6…) chưa thử, có thể nhanh
   hơn nữa (xu hướng: β lớn nhanh hơn trong tinh chỉnh).
5. Kiểm định dùng xấp xỉ chuẩn trên run; ô có SE = 0 (F_lock hằng 0 hai nhánh) cho p=0.5.
6. **Siêu dữ liệu `git_dirty`**: `meta.json` của mọi ô `e4_hu` ghi `git_dirty=true` dù mã
   đã commit sạch trước khi chạy (`git_sha` = f58023d6 cho `e4_hu_main`/`lowbeta`, 1e3a2020 cho
   `explore`). Nguyên nhân là lỗi trong `io._git_state`: pathspec `:!results` được chạy từ thư
   mục `src/hivemind` nên không loại `results/` ở gốc repo, và các ô đã ghi trước đó (chưa
   commit) bị tính là thay đổi. Không sửa `io.py` để tránh xung đột merge; ghi nhận ở đây.
7. Tuning mới theo từng ô nên siêu tham số không "tổng quát hóa" tới ô khác; nhưng vì kết luận
   là bác bỏ ở mọi ô, điều này không làm lợi cho ý tưởng.

## 6. Tái lập

```
python scripts/tune_e4.py --idea hu1 --alpha 0.1 0.05 --beta 0.2 --preset "near zero" \
  "evenly spaced" "near one" --seeds 10000 10001 --const-betas 0.05 0.2 0.4
python scripts/tune_e4.py --idea hu2 --alpha 0.1 0.05 --beta 0.05 0.2 --preset ... --seeds 10000 10001
python scripts/make_e4_hu_configs.py
python scripts/run.py configs/experiments/e4_hu_main.yaml --device cpu   # rồi _lowbeta, _explore
python scripts/analyze_e4_hu.py
```
Chi phí: tinh chỉnh ≈ 1.2 giờ CPU 1 luồng; đánh giá ≈ 1 giờ (chạy song song với agent khác).
