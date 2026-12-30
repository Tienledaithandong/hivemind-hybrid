# Bước 3 — Kế hoạch thí nghiệm

RQ: *Imitation coupling có tác dụng như cơ chế giảm phương sai (tăng "kích thước quần
thể hiệu dụng" B_eff) để chống lock-in của Cross Learning không — và có thể khai thác
nó để vừa nhanh hơn vừa ít lock-in hơn không?*

Mọi con số "ước tính" bên dưới **chưa đo**; sẽ benchmark ở Bước 4a.

---

## 1. Định nghĩa đo lường (chốt trước khi chạy)

Mỗi run = một quần thể N agent độc lập với các run khác, T bước, `num_samples=1`.
Thời gian chuẩn hoá τ = α·t, nên chọn **T = ⌈150/α⌉** (α=0.02 → 7500 bước; α=0.2 → 750)
để các α so sánh được ở cùng "thời gian học". Từ chẩn đoán: α=0.02 chưa hội tụ sau
2000 bước (p=0.727), 150/α là khoảng đủ.

Phân loại agent tại bước T (ngưỡng θ=0.98, báo cáo thêm 0.9 và 0.95 để kiểm độ nhạy):
- **đúng**: max π > θ trên tay tối ưu;
- **lock-in**: max π > θ trên tay sai;
- **chưa quyết định**: còn lại.

| Ký hiệu | Định nghĩa | Vai trò |
|---|---|---|
| **F_lock** | trung bình qua agent và run của tỉ lệ lock-in | *chỉ số chính* (H1, H2, H4–H6) |
| F_ok, F_undec | tương tự cho "đúng" / "chưa quyết định" | chặn việc lock-in thấp chỉ vì chưa hội tụ |
| t90 | bước đầu tiên p̄_opt > 0.9 (kiểm duyệt ở T) | tốc độ |
| AUC regret | Σ_t (q*_max − r̄_t) | hiệu quả cả quá trình |
| entropy, spread | entropy trung bình và độ lệch giữa các π_i | chẩn đoán cơ chế |

Đơn vị thống kê: **run** (không phải agent), vì khi có coupling các agent trong một run
tương quan mạnh. CI = bootstrap 10 000 lần trên run. Mỗi cấu hình **R = 200 run**
(sai số ≈ ±3.5 điểm % cho F_lock quanh 0.5; chỉ ±2 ở F_lock thấp).

**Common random numbers (CRN).** Mỗi nguồn ngẫu nhiên có generator riêng được gieo từ
(seed, tên luồng): nhiễu reward, lấy mẫu tay (inverse-CDF từ u cố định), chọn đối tác,
đồng xu imitation. Nhờ vậy khi đổi *luật* mà giữ seed, so sánh là cặp (paired), giảm
phương sai khi đánh giá các ý tưởng ở E4.

---

## 2. Thí nghiệm kiểm định giả thuyết

### E0 — Tái lập baseline & kiểm thử (cổng chặn, không phải kết quả khoa học)
Cài lại baseline bằng code vector hoá (R×N×A) và chứng minh nó khớp code gốc.
- Test bất biến: tổng π = 1, π ≥ 0, α+β ≤ 1 giữ simplex; seed → kết quả bit-giống nhau.
- Test hành vi: thuần imitation từ khởi tạo đều giữ p = 0.100 tuyệt đối (K1).
- Khớp số liệu chẩn đoán Bước 2 trong khoảng tin cậy: thuần CL (α=0.1) lock-in ≈ 59%;
  β ≥ 0.1 → ≈ 0%; t90 ≈ 1400–1500 ở (0.05, 0.05).
- **Tiêu chí qua cổng:** mọi số trên khớp trong ±2 CI. Không qua thì không chạy E1+.

### E1 — H1: lock-in của thuần CL tăng theo α
- Thiết kế: β = 0, α ∈ {0.02, 0.05, 0.1, 0.2}; thêm trục độ nhiễu gap ∈ {0.05, 0.1, 0.2}
  (khoảng cách giữa các tay giữ nguyên 0.033).
- Dự đoán (khuếch tán / drift): ở τ cố định, nhiễu tích lũy ∝ α ⇒ F_lock tăng đơn điệu
  theo α và theo gap. Fit logit(F_lock) ~ a + b·α (+ c·gap).
- **H1 bị bác bỏ nếu:** b không khác 0 (CI 95% chứa 0) hoặc F_lock không đơn điệu.

### E2 — H2: coupling hoạt động như tăng batch (B_eff)
- (a) *Đường chuẩn:* P-CL một learner với B ∈ {1, 2, 4, …, 256}: F_lock(B) tại mỗi α.
- (b) *Lưới coupled:* N=200, α ∈ {0.02, 0.05, 0.1, 0.2} × β ∈ {0, 0.01, 0.05, 0.2, 0.5, 0.8}
  (bỏ ô α+β>1), imitation đúng như baseline.
- (c) *Suy B_eff:* với mỗi ô, B_eff = giá trị B của đường chuẩn có F_lock bằng với ô đó
  (nội suy log-B; CI bằng bootstrap hai tầng).
- Dự đoán: (i) B_eff tăng đơn điệu theo β, từ ≈1 (β=0) đến bão hoà ≈ N; (ii) B_eff gần
  như hàm của **β/α** (hai α khác nhau cho các đường chồng lên nhau khi vẽ theo β/α);
  (iii) không bao giờ vượt B=N (coupling không thể tốt hơn gộp mẫu).
- **H2 bị bác bỏ nếu:** (i) sai, hoặc các đường theo β/α không chồng (kiểm bằng khoảng
  cách log-B giữa các α, ngưỡng > 1 bậc hai), hoặc F_lock(coupled) thấp hơn có ý nghĩa
  so với P-CL B=N (vi phạm dự đoán iii — sẽ cho thấy cơ chế khác ngoài giảm phương sai).

### E3 — H3: tín hiệu "thành công" trong imitation không đóng góp
Giữ nguyên mọi thứ, chỉ đổi xác suất sao chép p_copy:
1. `success` (baseline): p = r̄_j của đối tác;
2. `neutral-matched`: p = trung bình reward toàn quần thể tại bước đó (cùng tốc độ sao
   chép, **không** phụ thuộc đối tác — kiểm soát được confound "rate ≠ selection");
3. `anti`: p = 1 − r̄_j (đối chứng đảo chiều; nếu H3 đúng thì ≈ như hai loại trên);
- Ba môi trường: near zero (r̄≈0.25), evenly spaced (0.55), near one (0.75) —
  vì ở near-zero tốc độ sao chép thấp nên tác động có thể khác.
- Kiểm định tương đương TOST, **biên chốt trước**: |ΔF_lock| < 0.05 và |Δlog t90| < 0.15
  (≈ ±15%), ghép cặp theo CRN.
- **H3 bị bác bỏ nếu** `success` khác có ý nghĩa với `neutral-matched` ngoài biên ở bất
  kỳ môi trường nào. (Khi đó tín hiệu thành công có tác dụng và T1 chỉ đúng cục bộ.)

---

## 3. Bốn ý tưởng cải thiện (E4)

Mục tiêu chung: đẩy biên Pareto (t90 ↓, F_lock ↓) so với baseline tại cùng α.
Mỗi ý tưởng có giả thuyết và tiêu chí bác bỏ riêng.

### Heuristic

**Hu1 — β annealing ("đồng thuận rồi thả").** β_t = β₀·exp(−t/τ_β), τ_β ∈ {0.2T, 0.5T}.
Lý do: lock-in xảy ra sớm khi chọn lọc yếu hơn nhiễu; coupling mạnh lúc đầu chặn drift,
giảm dần để không cản agent ở pha sau. *Dự đoán:* F_lock ≈ coupling cố định, t90 không
tệ hơn. *Bác bỏ nếu:* không cải thiện Pareto so với β cố định tốt nhất cùng ngân sách.

**Hu2 — Sàn xác suất (ε-floor).** Sau mỗi bước: π ← (1−Aε)·π + ε, ε ∈ {1e-3, 1e-2}.
Lý do: baseline có min π ≈ 1e-45 (trạng thái hút). Sàn khôi phục khả năng thoát lock-in.
*Dự đoán:* F_lock → ~0 nhưng chặn trên p_opt ≤ 1 − (A−1)ε làm t90 (ngưỡng 0.9) chậm nhẹ
khi ε lớn. *Bác bỏ nếu:* F_lock không giảm, hoặc t90 tăng > 15%.

### Ý tưởng nghiên cứu

**Ac1 — Fermi imitation với ước lượng giá trị EMA (sửa K3 + T1).**
Mỗi agent giữ v_i = EMA(reward của chính nó, hệ số η). Xác suất sao chép là so sánh
cặp kiểu động học tiến hoá (Fermi/Traulsen): p_copy = σ(s·(v_j − v_i)), s là độ chọn lọc.
Lý do: (1) EMA nâng SNR lên ≈ √(1/η) lần, đưa nhiễu (0.1) xuống dưới khoảng cách tay
(0.033); (2) so sánh cặp loại bỏ thành phần trung hoà. *Giả thuyết H4:* chọn lọc thật
tạo lực thứ hai vượt giới hạn tốc độ do α đặt ra ⇒ t90 giảm ≥ 20% so với coupling trung
hoà cùng (α, β) mà F_lock không tăng quá 3 điểm % (không kém hơn). *Rủi ro thật:* sao
chép tham lam theo giá trị ồn có thể **tăng** lock-in; đây là lý do cần phép thử.
*Bác bỏ nếu:* t90 giảm < 20% hoặc F_lock tăng > 3 điểm.

**Ac2 — Maynard-CL cho quần thể (hoàn tất `update_policy_rl(is_cl=False)`; sửa T2).**
Chuẩn hoá cập nhật RL bằng baseline EMA của chính agent: Δπ = α·(e_a − π)·r/v̂_i.
Lý thuyết (bài báo gốc): MCL ≈ replicator Maynard = TRD co giãn thời gian theo 1/(reward
trung bình). *Giả thuyết H5:* (i) tốc độ học bất biến với mức reward ⇒ khoảng cách t90 giữa
near-zero và near-one nhỏ hơn rõ rệt so với CL; (ii) tại cùng F_lock, t90 thấp hơn CL ở
môi trường reward thấp. *Rủi ro:* chia cho v̂ ồn làm tăng phương sai ⇒ lock-in tăng; baseline
EMA (η_b ≈ 0.01 như `alpha_baseline` trong code gốc) giảm rủi ro nhưng khởi đầu v̂ phải
ổn định (khởi tạo bằng reward đầu như code gốc). *Bác bỏ nếu:* tỉ số t90(near-zero)/
t90(near-one) của MCL không nhỏ hơn của CL có ý nghĩa, hoặc F_lock tăng > 3 điểm.

### Ma trận so sánh E4
Baseline, Hu1, Hu2, Ac1, Ac2, và (nếu còn ngân sách) Ac1+Ac2. Cùng lưới (α, β) rút gọn
{0.05, 0.1} × {0.05, 0.2}; 3 môi trường; R=200; CRN; so sánh cặp với baseline,
hiệu chỉnh Holm cho 5 so sánh × 3 môi trường. **Mỗi ý tưởng được tinh chỉnh siêu tham số
trên các seed riêng (seed ≥ 10 000) rồi mới đánh giá trên seed 0–199** để tránh chọn theo
tập đánh giá.

---

## 4. Quy tắc diễn giải (chốt trước)

- "Cải thiện" = CI 95% của chênh lệch cặp loại trừ 0 theo hướng có lợi **và** vượt ngưỡng
  hiệu ứng ở trên **và** không vi phạm ràng buộc không-kém-hơn (F_lock ≤ +3 điểm).
- Kết quả âm được báo cáo đầy đủ như kết quả dương; không thêm cấu hình sau khi thấy dữ
  liệu mà không đánh dấu "khám phá, ngoài kế hoạch".
- Độ nhạy: lặp phân tích chính với θ ∈ {0.9, 0.95}, N ∈ {50, 1000} cho E2 (một α).

---

## 5. Kiến trúc code

```
HiveMind-Hybrid/
├── pyproject.toml            # chỉ khai báo numpy, tensorboard, pyyaml (không ghim torch)
├── configs/
│   ├── base.yaml             # mặc định (env, N, R, T, device)
│   └── experiments/          # e0_reproduce.yaml, e1_alpha.yaml, e2_beff.yaml, ...
├── src/hivemind/
│   ├── envs/                 # Bandit (Protocol) + LinearBandit; reward theo lô R×N
│   ├── learners/             # RLRule: CrossLearning, MaynardCrossLearning
│   ├── coupling/             # CouplingRule: None, Success, NeutralMatched, Anti, FermiEMA
│   │   └── partners.py       # PartnerSampler: Complete (không cần ma trận N×N)
│   ├── schedules.py          # Constant, ExpDecay (Hu1)
│   ├── constraints.py        # ProbFloor (Hu2), SimplexProjection
│   ├── population.py         # trạng thái R×N×A, ghép các rule thành 1 bước
│   ├── rng.py                # luồng ngẫu nhiên riêng + CRN
│   ├── metrics.py            # phân loại lock-in, t90, regret (thuần hàm, dễ test)
│   ├── registry.py           # tên trong config -> lớp
│   ├── runner.py             # config -> chạy -> TensorBoard + results
│   └── io.py                 # ghi results, băm config, git sha, môi trường
├── scripts/  run.py (CLI), analyze.py (tổng hợp, bảng, hình)
├── tests/
├── notebooks/colab_quickstart.ipynb
├── runs/       # TensorBoard: runs/<exp>/<cfg_name>/
├── results/    # kết quả có cấu trúc (bên dưới)
└── docs/
```

Ánh xạ SOLID: **S** — mỗi module một việc (metrics không biết TensorBoard); **O** — thêm
luật mới = thêm lớp + đăng ký, không sửa `population.py`; **L** — mọi `CouplingRule` hoán
đổi được vì cùng trả `Δπ` hợp lệ trên simplex (kiểm bằng test chung); **I** — Protocol
nhỏ (`RLRule`, `CouplingRule`, `PartnerSampler`, `Schedule`); **D** — `Population` và
`runner` phụ thuộc Protocol, không phụ thuộc lớp cụ thể. Mã theo PEP8 (kiểm bằng
`ruff`/`black --check` trong test), type hint đầy đủ, docstring.

**Ghi nhận kết quả.** TensorBoard: mỗi cấu hình log (mỗi k bước) p̄_opt, F_lock, F_undec,
reward, entropy, spread (trung bình ± độ lệch qua run) + `add_hparams` để so sánh cấu hình.
Không log từng run (quá nhiều); log chi tiết 1 run mẫu.

```
results/<exp_id>/<cfg_name>__<hash8>/
    config.yaml          # cấu hình đầy đủ đã giải quyết
    meta.json            # git sha, phiên bản torch/numpy, thiết bị, thời gian, seed
    metrics.json         # chỉ số tổng hợp + CI
    per_run.npz          # chỉ số từng run (để bootstrap/ghép cặp lại)
    curves.npz           # đường cong theo thời gian (đã giảm mẫu)
results/<exp_id>/summary.csv      # một dòng mỗi cấu hình
results/<exp_id>/figures/
```
Mỗi lần chạy kiểm thử cũng ghi vào `results/tests/<timestamp>/`. Cấu hình trùng hash sẽ
bị bỏ qua (có thể `--force`), nên chạy lại trên Colab bị ngắt vẫn tiếp tục được.

---

## 6. Ngân sách tính toán (ước tính, chưa đo)

Tensor R×N×A = 200×200×10 = 400k số/bước, khoảng 10 ms/bước trên CPU (ước tính) ⇒
E2 lưới chính ≈ 24 cấu hình × T trung bình ~3 200 bước ≈ 13 phút trên CPU 4 nhân; Colab
free (2 vCPU) có thể gấp đôi; GPU T4 nhanh hơn nhưng không cần thiết. E4 ≈ 6 phương
pháp × 4 ô × 3 môi trường ≈ vài chục phút. Tổng dự kiến dưới ~2 giờ Colab, chia được
thành nhiều phiên nhờ tiếp tục theo hash. Sẽ đo thật ở 4a và điều chỉnh R nếu cần.

## 7. Thứ tự thực hiện (mỗi cổng phải qua mới sang bước sau)

| Bước | Nội dung | Cổng qua |
|---|---|---|
| 4a | khung code + E0 | test xanh; khớp số chẩn đoán trong ±2 CI; benchmark thời gian |
| 4b | E1 (H1) | kết luận H1 có/không kèm CI |
| 4c | E2 (H2) | đường chuẩn P-CL chạy được; B_eff suy ra có CI |
| 4d | E3 (H3) | TOST ba môi trường |
| 4e | E4 (4 ý tưởng) | tinh chỉnh trên seed riêng, đánh giá trên seed 0–199 |
| 5 | báo cáo | đủ bảng, hình, kết quả âm, giới hạn |

## 8. Mối đe doạ tính hợp lệ (nêu trước)
- Chỉ bandit 10 tay tuyến tính, một khoảng cách giữa các tay; chưa chứng minh tổng quát
  sang môi trường khác (sigmoid, congestion).
- Ngưỡng 0.98 và T = 150/α là lựa chọn; có kiểm độ nhạy nhưng không loại trừ hoàn toàn.
- B_eff suy từ F_lock là chỉ số gián tiếp; chỉ có giá trị khi đường chuẩn đơn điệu.
- Số liệu Bước 2 là chẩn đoán 5 seed; E0 sẽ xác nhận hoặc điều chỉnh.
