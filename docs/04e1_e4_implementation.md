# Bước 4e (phần 1) — Cài đặt và kiểm thử bốn ý tưởng E4

Phạm vi: **chỉ cài đặt + kiểm thử + smoke run**. Chưa tinh chỉnh, chưa đánh giá trên seed
0–199, chưa có kết luận nào về H4/H5. Mọi con số trong smoke run (R=20, N=50, 300 bước) chỉ
chứng minh code chạy và ghi log, **không phải kết quả**.

## 1. Thay đổi trong code

| Thành phần | File | Ghi chú |
|---|---|---|
| `ExpDecaySchedule` (`exp_decay`) | `coupling/rules.py` | Hu1 |
| `constraints.py`: `Constraint`, `CONSTRAINTS`, `NoConstraint` (`none`), `ProbFloor` (`prob_floor`) | mới | Hu2 |
| `FermiEMACoupling` (`fermi_ema`) | `coupling/rules.py` | Ac1 |
| `MaynardCrossLearning` (`mcl`) + `RLRule.max_step` | `learners/` | Ac2 |
| `Config`: `coupling.schedule_params`, mục `constraint` | `config.py` | mặc định rỗng/`none` |
| `Population`: tham số `constraint`, kiểm tra `max_step + beta_max <= 1` | `population.py` | xem 1.1 |
| `factory.py`: truyền `horizon`, `schedule_params`, `constraint` | `factory.py` | |
| `configs/experiments/e4_smoke.yaml`, `scripts/tune_e4.py`, `tests/test_e4.py` | mới | |

### 1.1 Thay đổi ở `population.py` (để lên kế hoạch merge)
Chỉ ba chỗ nhỏ: (i) import `Constraint, NoConstraint`; (ii) thêm tham số cuối
`constraint: Constraint | None = None` và `self.constraint = constraint or NoConstraint()`;
kiểm tra simplex đổi từ `alpha + beta.maximum()` thành `rl_rule.max_step(alpha) +
beta.maximum()` (với CL, `max_step = alpha` nên y hệt cũ); (iii) dòng cập nhật cuối
`self.policies = self.constraint.apply(self.policies + rl_change + coupling_change)`.
Thân `step` không đổi gì khác. Với `NoConstraint` (trả cùng tensor) kết quả bit-giống cũ.

### 1.2 Tương thích hash
Trường mới bị **loại khỏi payload băm khi ở giá trị mặc định** (`schedule_params == {}`,
`constraint == none`). Đã kiểm: 23 cấu hình E0/E1/E1b có hash giống hệt code cũ, và test
`test_default_config_hash_unchanged` ghim hash của `Config()` mặc định.

## 2. Các luật

**Hu1 — `coupling.schedule: exp_decay`.** β_t = β₀·exp(−t/τ), `schedule_params`: đúng một
trong `tau_frac` (τ = tau_frac·T, T lấy từ `resolved_steps()`) hoặc `tau_steps`. β₀ là
`coupling.beta`. `maximum() = β₀` nên ràng buộc α+β₀ ≤ 1 ở `Population` đảm bảo α+β_t ≤ 1
mọi t (β_t giảm đơn điệu). Không mặc định cho τ (bắt buộc khai báo).

**Hu2 — `constraint: {name: prob_floor, params: {eps}}`.** π ← (1−Aε)π + ε sau mỗi bước.
Là tổ hợp lồi của π và chính sách đều ⇒ vẫn trên simplex, mọi tay ≥ ε, tay tối ưu ≤
1−(A−1)ε. Mặc định `eps=1e-3`; ε=0 là phép đồng nhất; A·ε ≥ 1 báo lỗi. Mặc định
constraint là `none`.

**Ac1 — `coupling.name: fermi_ema`, `params: {eta, s}`.** v_i ← (1−η)v_i + η r_i;
p_copy = σ(s·(v_j − v_i)) với v_j là EMA của đối tác (gather theo chỉ số đối tác). Mặc
định `eta=0.05`, `s=10` (**chưa tinh chỉnh**, chỉ là điểm khởi đầu hợp lý: Δ giữa hai tay
kề nhau 0.033 ⇒ s·Δ ≈ 0.33). Quy tắc khởi tạo: v lấy bằng reward quan sát đầu tiên (trong
`observe`); riêng ở bước 0 (trước khi có v) `copy_probability` dùng chính reward bước đó
thay cho v. `copy_probability` dùng v của các bước *trước* (độ trễ 1 bước), `observe` cập
nhật sau. Các trường hợp đặc biệt: `s=0` ⇒ p ≡ 0.5 (đồng xu không phụ thuộc reward, **không
phải** "không sao chép"); `eta=1` ⇒ Fermi cặp trên reward bước trước; `eta→0` ⇒ v đóng
băng ở reward đầu. Lưu ý: khác baseline, p_copy trung bình ≈ 0.5 (không phải r̄), nên với
cùng β tốc độ sao chép cao hơn baseline ở môi trường near-zero, thấp hơn ở near-one — đây
là confound cần nhớ khi đọc kết quả H4 (so với `neutral_matched` của agent B mới sạch).

**Ac2 — `rl.name: mcl`, `params: {eta_b, cap, v_floor}`.** v̂_i ← (1−η_b)v̂_i + η_b r_i
(cập nhật *trước* bước, đúng như `streaming_maynard_cross_learning` của code gốc, v̂ khởi
tạo bằng reward đầu); Δπ = α·min(r/v̂, cap)·(e_a − π). Mặc định `eta_b=0.01` (như
`alpha_baseline`), `cap=5`, `v_floor=1e-3`.
*Simplex:* bước RL là c·(e_a − π) với c = α·r/v̂; hợp lệ khi c ≤ 1 (cùng β: c + β ≤ 1).
r/v̂ có thể vượt 1/α (ví dụ near-zero, v̂ ≈ 0.15, r ≈ 0.5 ⇒ ≈ 3.3; reward đầu bằng 0 ⇒
v̂ chạm sàn). Code gốc xử lý bằng `clamp(0,1)` sau cập nhật (phá bảo toàn tổng); ở đây
dùng **cắt tỉ số r/v̂ ≤ cap** để giữ đúng simplex, và `Population` kiểm tra
`α·cap + β_max ≤ 1` (báo lỗi khi vi phạm). Hệ quả: lưới α=0.1, β=0.2 chạy được với cap=5
(0.7), nhưng nếu muốn α=0.2, β=0.2 thì phải cap ≤ 4. Việc cắt làm MCL lệch khỏi replicator
lý thuyết khi tỉ số lớn — nên báo cáo tần suất bị cắt ở bước đánh giá (chưa đo).

## 3. Bằng chứng kiểm thử
`tests/test_e4.py` (+ 29 test cũ giữ nguyên): tổng **47 test** xanh, `ruff check src
tests/test_e4.py scripts/tune_e4.py` sạch (hai lỗi D400 có sẵn ở `scripts/analyze_e1.py`
không thuộc phạm vi).
- Hash: mặc định không đổi; chỉ đổi khi đặt trường mới.
- Hu1: giá trị τ, β_0, β(τ)=β₀/e, maximum, bắt buộc đúng một τ; τ→∞ cho kết quả = β hằng;
  `Population` từ chối α+β₀>1 và giữ simplex khi α+β₀=1.
- Hu2: simplex, sàn ε, trần 1−(A−1)ε; ε=0 cho quỹ đạo `torch.equal` với không ràng buộc;
  sau 300 bước min π ≥ ε; ε quá lớn / âm báo lỗi.
- Ac1: p ∈ [0,1]; s=0 ⇒ 0.5; s lớn chọn đối tác tốt hơn; khởi tạo v và cập nhật EMA
  đúng công thức; eta=1 khớp công thức tay; bước 0; tham số sai báo lỗi; quần thể giữ simplex.
- Ac2: v̂=1 ⇒ trùng `CrossLearning`; bước đầu tỉ số = 1; EMA đúng; reward đầu 0 không chia
  cho 0, bước ≤ α·cap; môi trường near-zero α=0.2 vẫn trên simplex; `Population` từ chối
  α·cap+β>1.
- Runner (qua `run_config`): cả bốn luật chạy, `max_simplex_error < 1e-4`.
- `tune_e4`: từ chối seed < 10000 ở `check_tuning_seeds`, `build_candidates` và `main`; mọi
  lưới dựng được cấu hình hợp lệ.
- Smoke: `python scripts/run.py configs/experiments/e4_smoke.yaml` (6 ô, ≈4 giây, CPU, một
  luồng) ghi đủ `results/<exp>/<cfg>__<hash8>/` và thư mục TensorBoard `runs/e4_smoke/...`
  (hparams có thêm `schedule`, `constraint`).

## 4. Rủi ro đã biết
1. **Ac1**: sao chép tham lam theo giá trị ồn có thể tăng lock-in (đã nêu ở docs/03); p_copy
   không tỉ lệ với reward nên confound "tốc độ sao chép" (xem trên). Chọn s lớn + η lớn ⇒
   giống "chạy theo agent may mắn".
2. **Ac2**: chia cho v̂ ồn; cắt `cap` làm lệch lý thuyết; `v̂` khởi từ một reward duy nhất
   (có thể rất thấp) ⇒ bước đầu rất lớn (bị cắt bởi cap). `cap` là siêu tham số phụ ngoài kế
   hoạch gốc; phải ghi vào báo cáo.
3. **Hu2**: trần p_opt ≤ 1−(A−1)ε (ε=0.01 ⇒ 0.91) sát ngưỡng t90=0.9 và chặn hẳn ngưỡng
   θ=0.98 phân loại lock-in ⇒ với ε=0.01 không agent nào có thể "đúng" hay "lock-in" theo
   θ=0.98 (F_ok=F_lock=0 một cách cơ học, như thấy ở smoke). **Phải đọc Hu2 bằng chỉ số
   khác** (p_opt, regret) hoặc đo F_lock với π đã bỏ sàn; cần chốt trước khi đánh giá.
   Với ε=1e-3 trần là 0.991, qua được θ=0.98.
4. **Hu1**: τ_β phụ thuộc T; β₀ lớn + α lớn bị giới hạn bởi α+β₀ ≤ 1.
5. Ghép các luật (Ac1+Ac2): `max_step` của MCL được cộng với β_max; kiểm tra hiệu lực.
6. MCL và Fermi giữ trạng thái trong đối tượng luật, nên mỗi `Population` phải có thể hiện
   riêng (factory đã làm vậy); không tái dùng giữa hai quần thể.
7. Merge: `population.py`, `config.py`, `coupling/rules.py`, `coupling/__init__.py`,
   `factory.py` là các điểm có thể xung đột với nhánh của agent A (P-CL batch) và B
   (neutral_matched/anti); xung đột dự kiến chỉ là cạnh nhau trong cùng file.

## 5. Lưới tinh chỉnh đề xuất (seed ≥ 10 000, `scripts/tune_e4.py`)
Tinh chỉnh trên từng ô (α, β) ∈ {0.05, 0.1}×{0.05, 0.2} và 3 môi trường (hoặc dùng
`evenly spaced` rồi kiểm lại, quyết định ở bước 4e-2), R=50 run, T=⌈150/α⌉, ít nhất 2 seed.

| Ý tưởng | Lưới | Số điểm |
|---|---|---|
| Hu1 | τ_frac ∈ {0.2, 0.5} × β₀ ∈ {0.2, 0.4} (β₀ ≤ 1−α) | 4 |
| Hu2 | ε ∈ {1e-3, 3e-3, 1e-2} | 3 |
| Ac1 | η ∈ {0.02, 0.05, 0.1, 0.2} × s ∈ {3, 10, 30} | 12 |
| Ac2 | η_b ∈ {0.003, 0.01, 0.03} × cap ∈ {3, 5, 8} (α·cap+β ≤ 1) | 9 |

Luật chọn (ghi trước): trong các điểm có F_lock ≤ F_lock(baseline) + 0.03 chọn t90 nhỏ nhất;
nếu không điểm nào thỏa thì chọn F_lock nhỏ nhất. Các điểm vi phạm α·cap+β>1 hoặc α+β₀>1
bị bỏ (báo lỗi khi dựng). Ngoài lưới là "khám phá, ngoài kế hoạch".

## 6. Ma trận đánh giá (từ docs/03, chưa chạy)
- Phương pháp: Baseline, Hu1, Hu2, Ac1, Ac2, (nếu còn ngân sách) Ac1+Ac2.
- Lưới (α, β) = {0.05, 0.1} × {0.05, 0.2}; 3 môi trường (near zero, evenly spaced, near
  one); R=200, N=200, seed 0–199, CRN, so sánh ghép cặp với baseline cùng (α, β).
- Hiệu chỉnh Holm cho 5 so sánh × 3 môi trường.
- Tiêu chí (docs/03 §3–4): Ac1 cải thiện nếu t90 giảm ≥ 20% và F_lock không tăng quá 3
  điểm; Ac2 nếu tỉ số t90(near-zero)/t90(near-one) nhỏ hơn CL có ý nghĩa và F_lock không
  tăng quá 3 điểm; Hu1 phải thắng β cố định tốt nhất cùng ngân sách; Hu2 bác bỏ nếu F_lock
  không giảm hoặc t90 tăng > 15% (đọc kèm rủi ro số 3).
- Số cấu hình: 6 phương pháp × 4 ô × 3 môi trường = 72 ô × R=200.
