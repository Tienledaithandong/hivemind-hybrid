# Bước 4d — E3: tín hiệu "thành công" trong imitation (H3)

Cấu hình: `configs/experiments/e3_success_signal.yaml` (36 ô = 3 luật × 3 môi trường ×
α ∈ {0.05, 0.1} × β ∈ {0.05, 0.2}; 200 run × 200 agent, seed 0, T = ⌈150/α⌉, gap 0.1).
Phân tích: `scripts/analyze_e3.py` → `results/e3_success_signal/analysis.{md,json}` và
`figures/e3_forest.png`. Hai thí nghiệm bổ sung (ngoài kế hoạch, ghi rõ bên dưới):
`e3b_low_beta.yaml`, `e3c_long_horizon.yaml`.

## Cài đặt

- `neutral_matched` (`NeutralMatchedCoupling`): p_copy = trung bình reward của quần thể
  (theo từng run) tại bước đó, không phụ thuộc đối tác.
- `anti` (`AntiCoupling`): p_copy = 1 − r_j.
- Cả hai đăng ký trong `COUPLINGS`, không sửa `population.py`. Test
  `tests/test_h3_couplings.py`: giá trị p_copy, simplex giữ nguyên, reward trong [0,1], và
  **cùng seed ⇒ reward bước đầu giống hệt, và vị trí cả bốn luồng (arm, reward, partner,
  copy) trùng nhau sau 7 bước** ⇒ CRN ghép cặp theo chỉ số run. Hash config cũ không đổi
  (không sửa `config.py`).
- Preset đúng kế hoạch: trung bình các tay 0.25 / 0.55 / 0.75; với gap 0.1, reward nằm
  trong [0, 1] (near zero chạm đúng 0.0, near one chạm đúng 1.0; lớp bandit đã kiểm).

## Quy tắc phân tích (chốt trước khi xem số)

Δ = success − đối chứng, ghép cặp theo run. Thống kê: trung bình Δ, sai số chuẩn theo
run, xấp xỉ chuẩn cho p-value; CI 95% bootstrap (2000 lần) để báo cáo. TOST với biên
|ΔF_lock| < 0.05 và |Δlog t90| < 0.15 (p = max hai p một phía). "Ngoài biên" = kiểm
H0: |Δ| ≤ biên. Holm trong từng họ (đối chứng × chỉ số, 12 ô). Kết luận: H3 bị bác nếu
ở **bất kỳ** ô/môi trường nào success khác `neutral_matched` ngoài biên (có ý nghĩa sau
Holm); H3 được ủng hộ nếu mọi ô tương đương trên cả hai chỉ số; còn lại là "chưa kết luận".
Kiểm duyệt t90: dùng log(t90+1) với run bị kiểm duyệt gán T (cận dưới của t90); nếu
> 5% run bị kiểm duyệt ở một trong hai nhánh thì kiểm định t90 của ô đó **không đánh giá
được** (ngưỡng 5% chốt trước).

## Kết quả chính (E3, T = 150/α)

**success vs neutral_matched: H3 ĐƯỢC ỦNG HỘ** (24/24 kiểm định tương đương, Holm).

| môi trường | α | β | F_lock succ / neutral | Δlog t90 [CI 95%] | kiểm duyệt |
|---|---|---|---|---|---|
| near zero | 0.05 | 0.05 | 0.000 / 0.000 | −0.010 [−0.012, −0.009] | 0 / 0 |
| near zero | 0.05 | 0.2 | 0.000 / 0.000 | −0.015 [−0.018, −0.012] | 0 / 0 |
| near zero | 0.1 | 0.05 | 0.000 / 0.000 | −0.022 [−0.025, −0.018] | 0 / 0 |
| near zero | 0.1 | 0.2 | 0.000 / 0.000 | −0.030 [−0.035, −0.026] | 0 / 0 |
| evenly spaced | 0.05 | 0.05 | 0.000 / 0.000 | −0.019 [−0.023, −0.015] | 0 / 0 |
| evenly spaced | 0.05 | 0.2 | 0.000 / 0.000 | −0.023 [−0.028, −0.018] | 0 / 0 |
| evenly spaced | 0.1 | 0.05 | 0.000 / 0.000 | −0.034 [−0.041, −0.027] | 0 / 0 |
| evenly spaced | 0.1 | 0.2 | 0.000 / 0.000 | −0.041 [−0.049, −0.034] | 0 / 0 |
| near one | 0.05 | 0.05 | 0.000 / 0.000 | −0.024 [−0.030, −0.019] | 0 / 0 |
| near one | 0.05 | 0.2 | 0.000 / 0.000 | −0.024 [−0.031, −0.017] | 0 / 0 |
| near one | 0.1 | 0.05 | 0.000 / 0.000 | −0.046 [−0.056, −0.037] | 0 / 0 |
| near one | 0.1 | 0.2 | 0.000 / 0.000 | −0.047 [−0.058, −0.037] | 0 / 0 |

ΔF_lock = 0.0000 [0, 0] ở mọi ô. Bảng đầy đủ (kèm ΔF_ok, trạng thái từng ô) ở
`results/e3_success_signal/analysis.md`.

## Đọc kết quả một cách thận trọng

1. **F_lock bị "sàn" (floor effect): kiểm định F_lock gần như vô nghĩa ở lưới này.**
   Cả ba luật đều có F_lock = 0 ở hầu hết 36 ô (E0 đã cho thấy β ≥ 0.1 → 0; hoá ra β = 0.05
   cũng đủ). TOST trên một đại lượng hằng 0 thì "tương đương" hiển nhiên, không phải
   bằng chứng mạnh. Phần có thông tin của H3 là **t90**.
2. **t90: tương đương trong biên nhưng không bằng nhau.** `success` nhanh hơn
   `neutral_matched` 1–5% ở **cả 12 ô**, CI loại trừ 0 ở tất cả (nhỏ nhất −1.0%, lớn nhất
   −4.7%), lớn hơn khi α lớn và β lớn. Vậy tín hiệu thành công *có* tác dụng chọn lọc
   thật nhưng rất nhỏ (≪ biên 15%). H3 phát biểu "không đóng góp" nên chính xác hơn là:
   *đóng góp không đáng kể so với biên đã chốt*, không phải bằng 0. Tương tự
   ΔF_ok (khám phá, ngoài kế hoạch) luôn dương, +0.004 … +0.050 (ô lớn nhất: near one,
   α=0.1, β=0.2, nằm đúng mép biên 0.05 nếu áp biên F_lock lên F_ok).
3. **Cơ chế gợi ý:** reward trung bình của đối tác chỉ chênh vài phần trăm giữa các
   agent (khoảng cách tay 0.033 so với nhiễu 0.1), nên p_copy = r_j gần như hằng số
   quanh r̄; vì thế success ≈ neutral_matched là điều có thể dự đoán. Chưa kiểm.

## `anti` khác rõ ở môi trường reward cao (kết quả bất ngờ)

Ở near zero, `anti` ≈ `success` (|Δlog t90| ≤ 0.04). Ở evenly spaced và near one `anti`
**chậm hơn rõ**: Δlog t90 từ −0.07 đến −0.32 (α=0.05) và −0.16 đến −0.70 (α=0.1);
3 ô ngoài biên theo Holm (evenly spaced α=0.1 β=0.05; near one α=0.05 cả hai β), 1 ô
chưa kết luận, **2 ô không đánh giá được** (near one, α=0.1: 78% và 31% run của `anti`
bị kiểm duyệt ở τ=150). Lý do khả dĩ: ở reward cao `anti` sao chép ít (p ≈ 0.25) và
ưu tiên bắt chước đối tác *kém* nên kéo ngược; ở reward thấp tỉ lệ sao chép cao và hiệu
ứng chọn lọc bị lấn. F_lock của `anti` vẫn ≈ 0 ở lưới chính, nhưng ΔF_ok (khám phá) tới
+0.52 (near one, α=0.1): do còn "chưa quyết định" chứ không phải lock-in. Lưu ý: dự
đoán trong kế hoạch ("nếu H3 đúng thì anti ≈ hai loại còn lại") **không đúng** về t90 ở
môi trường reward cao; điều này cho thấy hướng của tín hiệu có tác dụng khi đủ lệch.
Hiểu H3 vì vậy là *độ lớn* của tác dụng chọn lọc ở success rất nhỏ, không phải "mọi
quy tắc chọn đối tác đều như nhau".

## Kiểm duyệt t90 và độ dài chạy (lệch kế hoạch, ghi rõ)

Với success và neutral_matched kiểm duyệt = 0% (ngoại lệ 0.5% với anti near one α=0.05).
Chỉ `anti` near one α=0.1 bị kiểm duyệt nhiều ở τ=150. Chạy thêm **E3c**
(`e3c_long_horizon.yaml`, near one, α=0.1, β ∈ {0.05, 0.2}, τ=300, cùng seed):

| β | success vs neutral Δlog t90 | success vs anti Δlog t90 | kiểm duyệt anti |
|---|---|---|---|
| 0.05 | −0.046 [−0.056, −0.037] (tương đương) | −0.865 [−0.896, −0.833] (ngoài biên) | 1% |
| 0.2 | −0.047 [−0.058, −0.037] (tương đương) | −0.676 [−0.713, −0.641] (ngoài biên) | 0% |

Tức `anti` chậm hơn success khoảng 2–2.4 lần (e^0.68, e^0.87) ở near one; kết luận
H3 (success vs neutral) không đổi.

## E3b (khám phá, ngoài kế hoạch): hạ β để F_lock khác 0

Vì F_lock bị sàn, chạy `e3b_low_beta.yaml`: α=0.1, β ∈ {0.005, 0.01, 0.02}, 3 môi
trường, 3 luật. Kết quả: success vs neutral vẫn **F_lock = 0.000 ở cả 9 ô** (chưa có ô
nào có công suất cho F_lock), Δlog t90 từ −0.019 đến −0.055 (cùng chiều, tương đương).
Ô near one β=0.005 có 12%/19% kiểm duyệt nên t90 không đánh giá được; nhãn tổng "chưa kết
luận" của E3b chỉ do ô này. Đáng chú ý: `anti` lúc này **tăng lock-in thật** ở near one:
F_lock = 0.306 (β=0.005), 0.150 (β=0.01), 0.034 (β=0.02) so với 0.000 của success
(ngoài biên ở hai ô đầu); ở evenly spaced β=0.005: 0.008. Đây là bằng chứng F_lock có
nhạy với *hướng* của tín hiệu (anti làm tệ hơn) khi β đủ nhỏ, nhưng success vs
neutral chưa tách ra được ở F_lock. Muốn có công suất F_lock cho cặp này cần β ≤ 0.001
(hoặc α lớn hơn, hoặc N nhỏ hơn) — chưa chạy.

## Kết luận H3

Theo luật đã chốt: **H3 được ủng hộ** (không ô nào, ở môi trường nào, success khác
neutral_matched ngoài biên). Giới hạn: (i) phần F_lock không có công suất vì sàn 0
(E3b cũng vậy), nên bằng chứng thực chất chỉ đến từ t90; (ii) tác dụng của success so
với neutral là nhất quán dương nhưng nhỏ (1–5% nhanh hơn), không phải bằng 0; (iii)
chỉ 2 α × 2 β × 1 gap × một họ bandit tuyến tính; (iv) biên 0.05 / 0.15 do ta chọn,
không phải ngưỡng có ý nghĩa nội tại; (v) `anti` khác biệt ở môi trường reward cao nên
"tín hiệu thành công không quan trọng" chỉ đúng khi so với kiểm soát trung hoà cùng
tốc độ sao chép, không đúng với mọi chính sách chọn đối tác.

## Chi phí và tái lập

36 ô E3 ≈ 10 phút, E3b ≈ 5 phút, E3c ≈ 1 phút trên CPU 2 luồng. Lệnh:
`python scripts/run.py configs/experiments/e3_success_signal.yaml --device cpu` rồi
`python scripts/analyze_e3.py [--root results/e3b_low_beta | results/e3c_long_horizon]`.
