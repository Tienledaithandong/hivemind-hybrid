# Bước 4e (phần 3) — Ac1 (H4) và Ac2 (H5): tinh chỉnh và đánh giá

Code: `scripts/tune_e4_ac.py` (tinh chỉnh + sinh `configs/experiments/e4_ac_eval.yaml`),
`scripts/analyze_e4_ac.py` (phân tích), luật mới `constant_rate` (`coupling/rules.py`,
`tests/test_constant_rate.py`). Kết quả: `results/e4_ac_tuning/` (chỉ seed >= 10 000),
`results/e4_ac/` (đánh giá seed 0, `analysis_ac.{md,json}`). Mọi bảng dưới đây lấy từ
`analysis_ac.md`. Hu1/Hu2 do agent khác phụ trách, không nằm ở đây.

## 1. Quy trình (chốt trước khi xem dữ liệu đánh giá)

1. **Tinh chỉnh** (seed 10 000 và 10 001, R = 50, N = 200, T = ceil(150/alpha)), *từng ô*
   (alpha, beta, môi trường) = 12 ô lưới chính + 2 ô small-beta; lưới đúng như
   docs/04e1 §5 (Ac1: eta x s = 12 điểm; Ac2: eta_b x cap = 9 điểm, bỏ điểm vi phạm
   alpha·cap + beta <= 1; không điểm nào bị bỏ). Luật chọn: trong các điểm có F_lock <=
   F_lock(baseline) + 0.03 (trung bình hai seed) chọn t90 nhỏ nhất.
2. **Đánh giá** seed 0 (R = 200, N = 200, CRN), alpha {0.05, 0.1} x beta {0.05, 0.2} x 3
   môi trường, T = ceil(150/alpha). Ô `baseline` (`success`, CL) và `neutral_matched` lấy
   từ `results/e3_success_signal` (cùng hash cấu hình nên cùng kết quả từng run).
3. **Đối chứng khớp tốc độ cho Ac1**: `constant_rate` (xác suất sao chép hằng p = 0.5,
   không phụ thuộc reward hay đối tác). Đo p_copy trung bình của Ac1 (eta 0.2, s 30,
   beta 0.2, R = 20, 1500 bước, seed 10 000): **0.500** ở cả near zero và near one (do đối
   xứng của sigmoid trên v_j - v_i), nên p = 0.5 khớp tốc độ sao chép của Ac1.
4. **Quy tắc** (docstring `analyze_e4_ac.py`): ghép cặp theo run, delta = ý tưởng - đối
   chứng. Ac1 "cải thiện" một ô nếu kiểm định một phía bác H0 "t90 giảm < 20%" **và** H0
   "F_lock tăng >= 3 điểm" (p của ô = max hai p). Ac2 theo H5: tỉ số t90(near zero)/
   t90(near one) của MCL nhỏ hơn của CL (một phía) với F_lock không kém hơn 3 điểm ở cả
   ba môi trường; thêm (ii) t90 thấp hơn CL theo từng môi trường. Môi trường "ủng hộ" nếu
   4/4 ô cải thiện, "bác" nếu 0/4, còn lại "hỗn hợp"; kết luận chung "ủng hộ" nếu cả 3 môi
   trường ủng hộ, "bác" nếu cả 3 bác. Chuẩn hoá xấp xỉ chuẩn trên hiệu cặp theo run, CI
   bootstrap 2000 lần, log(t90 + 1) (t90 bị kiểm duyệt tại T; ngưỡng kiểm duyệt 5%).
   **Holm** trong từng họ (ý tưởng, đối chứng): Ac1 x {baseline, neutral_matched,
   rate-matched}: mỗi họ **12** kiểm định; Ac2 vs CL: họ (ii) **12**, họ tỉ số (i) **4**.
   `analysis_ac.json["holm_ready"]` có **52** p-value thô (Ac1 x 3 đối chứng x 12 + Ac2 x 12 +
   tỉ số x 4) để gộp Holm chéo 5 ý tưởng x 3 môi trường; với so sánh "vs baseline" của
   riêng tôi (Ac1 12 + Ac2 12 = 24 kiểm định, 2 ý tưởng) dùng cột `comparator = baseline`.
   Nhiều p thô nhỏ hơn mức tràn số double (hiển thị 0, thực chất < 1e-300).

## 2. Kết quả tinh chỉnh (seed >= 10 000, trung bình 2 seed, R = 50)

t90 baseline / điểm chọn của Ac1 / điểm chọn của Ac2 (F_lock trong ngoặc; mọi điểm chọn
thoả không-kém-hơn, trừ ô cuối-1 của Ac2 nêu dưới):

| ô | t90 baseline | Ac1 (eta/s) | t90 Ac1 | Ac2 (eta_b/cap) | t90 Ac2 (F_lock) |
|---|---|---|---|---|---|
| near zero a0.05 b0.05 | 1376 | 0.2/30 | 1069 | 0.003/8 | 442 (0.000) |
| near zero a0.05 b0.2 | 1367 | 0.2/30 | 781 | 0.003/8 | 384 (0.000) |
| near zero a0.1 b0.05 | 706 | 0.2/30 | 511 | 0.003/8 | 288 (0.000) |
| near zero a0.1 b0.2 | 681 | 0.2/30 | 379 | 0.003/8 | 197 (0.000) |
| even a0.05 b0.05 | 1375 | 0.2/30 | 850 | 0.003/3 | 863 (0.000) |
| even a0.05 b0.2 | 1356 | 0.2/30 | 563 | 0.003/3 | 827 (0.000) |
| even a0.1 b0.05 | 710 | 0.2/30 | 399 | 0.003/3 | 468 (0.000) |
| even a0.1 b0.2 | 671 | 0.2/30 | 265 | 0.003/3 | 410 (0.000) |
| near one a0.05 b0.05 | 1383 | 0.2/30 | 741 | 0.003/3 | 1145 (0.000) |
| near one a0.05 b0.2 | 1349 | 0.2/30 | 468 | 0.003/3 | 1127 (0.000) |
| near one a0.1 b0.05 | 712 | 0.2/30 | 347 | 0.003/3 | 604 (0.000) |
| near one a0.1 b0.2 | 671 | 0.2/30 | 217 | 0.003/3 | 546 (0.000) |
| small-beta even a0.1 b0.002 | 1472 (F 0.011) | 0.1/30 | 1301 (F 0.004) | 0.01/3 | 1496 (F 0.076, **vi phạm**) |
| small-beta even a0.1 b0.01 | 889 | 0.1/30 | 624 | 0.003/3 | 771 (0.000) |

Nhận xét tinh chỉnh (chỉ trên seed tinh chỉnh, chưa phải kết quả):
- **Ac1 luôn chọn góc lưới (eta = 0.2, s = 30)** ở mọi ô lưới chính: t90 giảm đơn điệu theo
  cả eta và s, nên tối ưu nằm *ngoài* lưới đã chốt. Chưa mở rộng lưới (sẽ là "khám phá,
  ngoài kế hoạch"); đánh giá bên dưới vì vậy là cận dưới thận trọng của Ac1 tinh chỉnh
  tốt hơn, nhưng cũng nghĩa là siêu tham số chọn ở biên.
- Ac2 luôn chọn eta_b = 0.003 (nhỏ nhất); cap = 8 ở near zero, 3 (nhỏ nhất) ở hai môi
  trường còn lại; lại ở biên lưới.
- Ở beta = 0.002 mọi điểm Ac2 đều vi phạm F_lock <= baseline + 0.03; luật chọn rơi về
  "F_lock nhỏ nhất" (điểm chọn vẫn F_lock 0.076).

## 3. Kết quả đánh giá seed 0

### 3.1 Ac1 (H4): Fermi-EMA, so với ba đối chứng

Ac1 giảm t90 so với baseline từ **-22.8% đến -67.6%** ở cả 12 ô (CI hẹp, vd near zero
a0.05 b0.05: -22.8% [-23.2, -22.3]; near one a0.1 b0.2: -67.6% [-68.4, -66.7]); F_lock
= 0.000 ở cả hai nhánh mọi ô (dF = 0), F_ok 0.99–1.00 so với 0.91–0.97 của baseline;
kiểm duyệt 0%. Cả 12 ô "cải thiện" sau Holm (p thô < 1e-300). Khác biệt so với
`neutral_matched` và đối chứng khớp tốc độ gần như y hệt vì **cả hai đối chứng đều xấp xỉ
baseline** (đối chứng khớp tốc độ: t90 1397–1429 ở alpha 0.05, 701–822 ở alpha 0.1, so
với baseline 1374–1388 và 679–729).

| env | a | b | t90 Ac1 / rate-matched | rel t90 vs rate-matched [CI 95%] | rel t90 vs baseline |
|---|---|---|---|---|---|
| near zero | 0.05 | 0.05 | 1071 / 1397 | -23.3% [-23.7, -22.8] | -22.8% |
| near zero | 0.05 | 0.2 | 782 / 1390 | -43.6% [-44.1, -43.2] | -43.0% |
| near zero | 0.1 | 0.05 | 514 / 717 | -28.2% [-28.8, -27.6] | -27.5% |
| near zero | 0.1 | 0.2 | 380 / 701 | -45.6% [-46.2, -45.0] | -44.1% |
| even | 0.05 | 0.05 | 856 / 1408 | -39.1% [-39.9, -38.3] | -37.8% |
| even | 0.05 | 0.2 | 568 / 1400 | -59.3% [-59.9, -58.7] | -58.3% |
| even | 0.1 | 0.05 | 402 / 764 | -47.1% [-48.1, -46.2] | -44.0% |
| even | 0.1 | 0.2 | 267 / 715 | -62.4% [-63.2, -61.6] | -60.6% |
| near one | 0.05 | 0.05 | 743 / 1429 | -47.8% [-48.7, -46.9] | -46.0% |
| near one | 0.05 | 0.2 | 474 / 1402 | -66.0% [-66.7, -65.3] | -65.2% |
| near one | 0.1 | 0.05 | 348 / 822 | -57.3% [-58.4, -56.3] | -51.9% |
| near one | 0.1 | 0.2 | 218 / 725 | -69.5% [-70.3, -68.7] | -67.6% |

**Kết luận H4: ĐƯỢC ỦNG HỘ** theo luật chốt trước (t90 giảm >= 20% **và** F_lock không
tăng quá 3 điểm), ở cả ba môi trường (3/3 "ủng hộ", 12/12 ô) và **sống sót trước đối
chứng khớp tốc độ** (cũng 12/12) và trước `neutral_matched` (12/12). Rate-matched control
làm confound "tốc độ sao chép" bị loại: lợi ích đến từ *chọn lọc theo giá trị* chứ không
phải do sao chép nhiều hơn/ít hơn (p_copy của Ac1 trung bình đúng 0.5, bằng đối chứng).
Ô yếu nhất (near zero, a0.05 b0.05, -22.8%) chỉ hơn ngưỡng 20% khoảng 3 điểm, nên H4
"đạt ngưỡng" chứ không dư dả ở môi trường reward thấp / beta thấp.

### 3.2 Ac2 (H5): Maynard-CL so với CL

(i) Tỉ số t90(near zero)/t90(near one):

| a | b | tỉ số MCL | tỉ số CL | dlog (MCL - CL) [CI] |
|---|---|---|---|---|
| 0.05 | 0.05 | 0.38 | 1.00 | -0.963 [-0.984, -0.941] |
| 0.05 | 0.2 | 0.34 | 1.00 | -1.093 [-1.119, -1.070] |
| 0.1 | 0.05 | 0.46 | 0.97 | -0.751 [-0.776, -0.725] |
| 0.1 | 0.2 | 0.36 | 1.00 | -1.022 [-1.051, -0.993] |

(ii) t90 từng môi trường (MCL so với CL, F_lock đều 0.000/0.000, dF = 0, kiểm duyệt 0%):
near zero **-60% đến -72%** (vd 444 vs 1388; 198 vs 682), even -33% đến -40%, near one
-14% đến -20%; cả 12 ô "cải thiện" (p thô < 1e-300).

**Hai cách đọc H5(i) cho kết quả trái ngược, cần nói rõ:**
- *Luật bác bỏ viết ở docs/03* ("tỉ số t90(near zero)/t90(near one) của MCL không nhỏ hơn
  của CL") **được thoả**: tỉ số MCL 0.34–0.46 nhỏ hơn rõ rệt so với CL ~1.00 (4/4 ô, Holm).
  Về mặt chữ, H5 **không bị bác** (và 4/4 ô + (ii) 12/12 ô "cải thiện").
- *Ý định của giả thuyết* ("tốc độ học bất biến với mức reward ⇒ khoảng cách t90 giữa
  near zero và near one nhỏ hơn") **bị vi phạm**: baseline CL đã gần như bất biến theo mức
  reward (tỉ số ≈ 1.00, vì CL chỉ nhạy với khoảng cách giữa các tay, không nhạy với mức
  reward chung), còn MCL **tạo ra** một khoảng cách lớn theo chiều ngược lại (nhanh gấp
  2.2–2.9 lần ở near zero so với near one, đúng như co giãn thời gian 1/r̄). Độ lớn
  khoảng cách |log tỉ số| của MCL lớn hơn của CL ở cả 4 ô (+0.75 … +1.07, CI không chứa
  0, cột `abs_gap_ci`). `analysis_ac.json["h5"]` ghi hai nhãn: `verdict_literal =
  SUPPORTED`, `verdict_intended_gap = REJECTED`.

Vì vậy kết luận trung thực: **MCL nhanh hơn CL ở mọi môi trường, nhiều nhất ở reward thấp
(đúng với H5(ii): t90 thấp hơn ở near zero, F_lock không tăng), nhưng không làm tốc độ học
bất biến theo mức reward; luật bác bỏ chữ viết bị thoả còn ý nghĩa "bất biến" thì không**.
Phần "H5(ii) tại cùng F_lock" thoả không điều kiện vì F_lock = 0 ở cả hai nhánh (xem 4).

## 4. Phần khám phá, ngoài kế hoạch: beta nhỏ (alpha = 0.1, evenly spaced)

Dựng sau khi biết F_lock bị sàn 0 ở lưới chính (kế hoạch giao việc), với siêu tham số
tinh chỉnh riêng trên seed >= 10 000 (bảng §2) và đánh giá seed 0; **không** nằm trong họ
Holm, không có kết luận chính thức. Ghi nhận kiểm duyệt: ở beta = 0.002 với T = 1500,
79% run của baseline, 100% của rate-matched, 97% của Ac2 và 12% của Ac1 chưa đạt t90, nên
t90 ở dòng này chỉ là cận dưới và không so sánh được một cách sạch.

| ý tưởng vs đối chứng | beta | t90 ý tưởng / đối chứng | rel t90 | F_lock ý tưởng / đối chứng | kiểm duyệt |
|---|---|---|---|---|---|
| Ac1 vs baseline | 0.002 | 1315 / 1480 | -11.5% | 0.005 / 0.011 | 0.12 / 0.79 |
| Ac1 vs rate-matched | 0.002 | 1315 / 1500 | -12.8% | 0.005 / 0.045 | 0.12 / 1.00 |
| rate-matched vs baseline | 0.002 | 1500 / 1480 | +1.4% | 0.045 / 0.011 | 1.00 / 0.79 |
| Ac2 vs baseline | 0.002 | 1497 / 1480 | +1.2% | 0.083 / 0.011 | 0.97 / 0.79 |
| Ac1 vs baseline | 0.01 | 630 / 899 | -29.8% | 0.000 / 0.000 | 0 / 0 |
| Ac1 vs rate-matched | 0.01 | 630 / 1011 | -37.5% | 0.000 / 0.000 | 0 / 0 |
| rate-matched vs baseline | 0.01 | 1011 / 899 | +12.5% | 0.000 / 0.000 | 0 / 0 |
| Ac2 vs baseline | 0.01 | 793 / 899 | -12.2% | 0.000 / 0.000 | 0 / 0 |

Đọc: (a) ở beta = 0.002, F_lock có tín hiệu: **Ac1 thấp hơn baseline** (0.005 so với
0.011, dF = -0.0056, CI [-0.0066, -0.0046]) và thấp hơn rõ so với rate-matched (0.045);
rate-matched **tăng** F_lock (+3.4 điểm, vượt biên 3 điểm), tức sao chép với tốc độ hằng
0.5 không phải "miễn phí" — chọn lọc theo giá trị của Ac1 là phần hữu ích. (b) **Ac2 làm
F_lock xấu đi +7.2 điểm** ở beta = 0.002 (0.083 so với 0.011), đúng rủi ro đã nêu ở
docs/04e1: chia cho v̂ nhiễu tăng phương sai và lock-in khi coupling yếu; ở beta = 0.01
thì không còn thấy (F_lock 0 cả hai). (c) Ac1 vẫn nhanh hơn baseline ở beta = 0.01.

## 5. Hạn chế và lệch kế hoạch (ghi rõ)

1. **Sàn F_lock.** Ở mọi ô lưới chính F_lock = 0 ở baseline và ở cả hai ý tưởng, nên ràng
   buộc "F_lock <= +3 điểm" thoả một cách tầm thường; bằng chứng thực chất chỉ ở t90. Rủi
   ro lock-in của Ac1/Ac2 chỉ được thử ở phần khám phá beta nhỏ, nơi Ac1 ổn và Ac2 thất bại
   ở beta = 0.002.
2. **Siêu tham số ở biên lưới** (Ac1: eta = 0.2, s = 30 mọi ô; Ac2: eta_b = 0.003, cap ở
   biên). Tối ưu có thể nằm ngoài; lưới không được mở rộng (kế hoạch cấm thêm cấu hình
   sau khi thấy dữ liệu).
3. **Tinh chỉnh theo từng ô** (14 ô x 2 seed, R = 50) thay vì một bộ siêu tham số chung:
   quyết định "4e-2" mà docs/04e1 §5 để mở. Với Ac2, siêu tham số khác nhau theo môi trường
   (cap 8 ở near zero, 3 nơi khác), nên so sánh giữa các môi trường (tỉ số (i)) còn bị ảnh
   hưởng bởi việc tinh chỉnh riêng từng môi trường.
4. **Quy tắc H5(i) mâu thuẫn nội bộ** (luật bác bỏ về "tỉ số nhỏ hơn" vs. ý định "khoảng
   cách nhỏ hơn"); báo cáo cả hai (§3.2), không chọn cái thuận lợi.
5. **Ngưỡng 20% của H4 áp lên log(t90 + 1)**; hiệu ứng rất lớn so với ngưỡng ở 11/12 ô
   nên kết luận không nhạy với chi tiết này.
6. Chỉ một seed đánh giá (0), một họ bandit tuyến tính, một khoảng cách gap = 0.1; Ac1
   không được so với đối chứng khớp tốc độ ở tốc độ khác 0.5 (chỉ p = 0.5, bằng p_copy
   trung bình đo được của Ac1).
7. `meta.json` ghi `git_dirty: true` ở mọi ô, mã đã commit (`git_sha` trong meta) và sạch;
   nguyên nhân là `io._git_state` chạy từ thư mục `src/hivemind` nên pathspec `:!results`
   không loại thư mục `results/` ở gốc (kết quả đang ghi chưa commit). Giống E3; không sửa
   ở nhánh này để tránh xung đột.
8. `analysis_ac.json["holm_ready"]` dùng tiêu chí khác nhau cho Ac1 (>= 20%) và Ac2 (chỉ
   "nhanh hơn", H5 không có ngưỡng hiệu ứng) — cần nhớ khi gộp Holm chéo 5 ý tưởng.

## 6. Tái lập

```
export PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python scripts/tune_e4_ac.py run      # ~60 phút CPU, resumable
python scripts/tune_e4_ac.py select   # selected.json + e4_ac_eval.yaml
python scripts/run.py configs/experiments/e4_ac_eval.yaml --device cpu
python scripts/analyze_e4_ac.py
```
44 ô đánh giá (36 lưới chính + 8 small-beta) ≈ 10 phút trên 2 luồng.
