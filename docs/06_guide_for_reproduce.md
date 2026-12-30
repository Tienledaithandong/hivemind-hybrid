# Hướng dẫn tái lập kết quả

Tài liệu này ghi lại **cách các kết quả trong `results/` đã được tạo ra**. Các lệnh dưới đây
được tổng hợp từ cấu hình, script và báo cáo `docs/04*.md`; khi viết tài liệu này **không có
lệnh nào được chạy lại**. Thời gian chỉ ghi khi báo cáo gốc đã đo (CPU, 1–2 luồng); chỗ nào
không có số thì ghi "không ghi lại".

## 0. Quy ước chung

- Thư mục làm việc là gốc repo `HiveMind-Hybrid/`; môi trường:
  `uv venv .venv && source .venv/bin/activate && uv pip install -e ".[dev]"` (xem `README.md`).
- Mọi lần chạy dùng **CPU** (`--device cpu`). Tính toán trên GPU cho luồng ngẫu nhiên khác, nên
  kết quả CPU và GPU không so cặp được; GPU cũng gần như không nhanh hơn (3,3 so với 4,6 ms/bước).
- Giới hạn luồng khi chạy song song: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` (hoặc 1).
- **Seed 0** dùng để đánh giá; **seed ≥ 10000** chỉ dùng để tinh chỉnh siêu tham số (E4).
- `scripts/run.py <yaml>` bỏ qua cấu hình đã có kết quả (cùng hash cấu hình), nên chạy lại không
  ghi đè; `--force` mới tính lại, `--only TÊN ...` chọn từng ô.
- Mỗi ô ghi vào `results/<exp_id>/<tên>__<hash8>/` (`config.yaml`, `meta.json`, `metrics.json`,
  `per_run.npz`, `curves.npz`) cùng `results/<exp_id>/summary.csv`; TensorBoard ở
  `runs/<exp_id>/...` (`tensorboard --logdir runs`).
- Kiểm tra mã: `pytest -q` (68 test lúc gộp) và `ruff check .`.

## 1. Bảng tóm tắt

| Bước | Config | Lệnh chạy | Phân tích | Kết quả | Báo cáo |
|---|---|---|---|---|---|
| E0 (cổng tái lập) | `e0_reproduce.yaml` | `run.py` | `check_e0.py` | `results/e0_reproduce/` | `04a` |
| E1 (H1) | `e1_lockin.yaml` | `run.py` | `analyze_e1.py` | `results/e1_lockin/` | `04b` |
| E1b (α nhỏ) | `e1b_small_alpha.yaml` | `run.py` | đọc `summary.csv` | `results/e1b_small_alpha/` | `04b` (cuối) |
| E2 (H2) | `e2a_pcl_calibration.yaml`, `e2b_coupled_grid.yaml`, `e2c_t90_size_check.yaml` | `run.py` | `analyze_e2.py` | `results/e2a_*`, `e2b_*`, `e2c_*` | `04c` |
| E2d (thăm dò) | `e2d_calibration_fine.yaml`, `e2d_small_beta.yaml`, `e2d_sensitivity.yaml` | `run.py` | `analyze_e2d.py` | `results/e2d_*` | `04c2` |
| E3 (H3) | `e3_success_signal.yaml` (+ `e3b_low_beta`, `e3c_long_horizon`) | `run.py` | `analyze_e3.py` | `results/e3*/` | `04d` |
| E4 Hu1/Hu2 | `e4_hu_main/lowbeta/explore.yaml` | `tune_e4.py`, `make_e4_hu_configs.py`, `run.py` | `analyze_e4_hu.py` | `results/e4_hu*/` | `04e2` |
| E4 Ac1/Ac2 | `e4_ac_eval.yaml` | `tune_e4_ac.py`, `run.py` | `analyze_e4_ac.py` | `results/e4_ac*/` | `04e3` |
| E4 gộp (Holm) | — | — | `analyze_e4_merged.py` | `results/e4_merged/` | (báo cáo này) |

## 2. Lệnh cho từng bước

Mọi lệnh bên dưới có dạng `python scripts/<tên>.py ...`; đặt trước
`OMP_NUM_THREADS=2` khi chạy song song với việc khác.

### E0 — cổng tái lập (≈ 2,5 phút CPU)
```
python scripts/run.py configs/experiments/e0_reproduce.yaml --device cpu
python scripts/check_e0.py            # thoát khác 0 nếu có kiểm tra không qua
```
Đã cho kết quả: 9/9 kiểm tra qua (`docs/04a_scaffold_and_e0.md`).

### E1 — lock-in theo α và nhiễu (≈ 3 phút CPU)
```
python scripts/run.py configs/experiments/e1_lockin.yaml --device cpu
python scripts/analyze_e1.py          # -> results/e1_lockin/analysis.{md,json}
```
Lưới 4 × 3 (α × gap), β = 0, T = ⌈150/α⌉. Đã chạy nền bằng `nohup`; ô dài nhất (α = 0,02)
mất vài chục giây.

### E1b — α nhỏ và kiểm hội tụ (≈ 11 phút CPU, 4 ô: 248 + 93 + 119 + 232 giây)
```
python scripts/run.py configs/experiments/e1b_small_alpha.yaml --device cpu
```
Không có script phân tích riêng: các số trong `docs/04b_e1_lockin.md` (phần bổ sung) lấy từ
`results/e1b_small_alpha/summary.csv` và `per_run.npz`.

### E2 — đường chuẩn P-CL và lưới coupled (chạy bởi agent song song; tổng thời gian không ghi lại)
```
python scripts/run.py configs/experiments/e2a_pcl_calibration.yaml --device cpu   # 40 ô
python scripts/run.py configs/experiments/e2b_coupled_grid.yaml    --device cpu   # 24 ô
python scripts/run.py configs/experiments/e2c_t90_size_check.yaml  --device cpu   # 4 ô, thăm dò
python scripts/analyze_e2.py                       # F_lock, chỉ số đã đăng ký trước
python scripts/analyze_e2.py --metric t90          # thăm dò, ngoài kế hoạch
```
Mặc định `--calibration results/e2a_pcl_calibration`, `--coupled results/e2b_coupled_grid`.
P-CL là lớp `src/hivemind/batch_population.py`.

### E2d — β nhỏ (thăm dò, ≈ 25 phút CPU 1 luồng; ô N = 1000 ≈ 90 giây mỗi ô)
```
python scripts/run.py configs/experiments/e2d_calibration_fine.yaml --device cpu
python scripts/run.py configs/experiments/e2d_small_beta.yaml       --device cpu
python scripts/run.py configs/experiments/e2d_sensitivity.yaml      --device cpu
python scripts/analyze_e2d.py
python scripts/analyze_e2d.py --sensitivity
```
Luật quyết định được ghi trong phần mô tả của `e2d_small_beta.yaml` trước khi chạy.

### E3 — tín hiệu "thành công" (36 ô ≈ 10 phút, E3b ≈ 5 phút, E3c ≈ 1 phút, 2 luồng)
```
python scripts/run.py configs/experiments/e3_success_signal.yaml --device cpu
python scripts/analyze_e3.py
python scripts/run.py configs/experiments/e3b_low_beta.yaml     --device cpu   # ngoài kế hoạch
python scripts/analyze_e3.py --root results/e3b_low_beta
python scripts/run.py configs/experiments/e3c_long_horizon.yaml --device cpu   # ngoài kế hoạch
python scripts/analyze_e3.py --root results/e3c_long_horizon
```
Hai bộ E3b/E3c được thêm sau khi thấy dữ liệu và được gắn nhãn "ngoài kế hoạch".

### E4 — Hu1 (β annealing) và Hu2 (ε-floor) (tinh chỉnh ≈ 1,2 giờ CPU 1 luồng, đánh giá ≈ 1 giờ)
```
# tinh chỉnh trên seed >= 10000 (script từ chối seed < 10000)
python scripts/tune_e4.py --idea hu1 --alpha 0.1 0.05 --beta 0.2 \
  --preset "near zero" "evenly spaced" "near one" --seeds 10000 10001 \
  --const-betas 0.05 0.2 0.4
python scripts/tune_e4.py --idea hu2 --alpha 0.1 0.05 --beta 0.05 0.2 \
  --preset "near zero" "evenly spaced" "near one" --seeds 10000 10001
python scripts/make_e4_hu_configs.py          # sinh e4_hu_*.yaml từ kết quả tinh chỉnh
# đánh giá trên seed 0
python scripts/run.py configs/experiments/e4_hu_main.yaml    --device cpu
python scripts/run.py configs/experiments/e4_hu_lowbeta.yaml --device cpu   # thăm dò
python scripts/run.py configs/experiments/e4_hu_explore.yaml --device cpu   # thăm dò
python scripts/analyze_e4_hu.py
```
Lệnh `tune_e4.py` ở đây là dạng đầy đủ theo `docs/04e2_e4_heuristics.md` mục 6 (tài liệu đó
ghi `--preset ...` cho Hu2; ở trên tôi điền ba môi trường cho khớp với Hu1). Các ô thăm dò dùng
thêm `--grid` và `--tag`; chi tiết ở tài liệu đó.

### E4 — Ac1 (Fermi + EMA) và Ac2 (Maynard-CL) (tinh chỉnh ≈ 60 phút, 44 ô đánh giá ≈ 10 phút, 2 luồng)
```
python scripts/tune_e4_ac.py run       # tinh chỉnh seed 10000, 10001; có thể chạy lại tiếp
python scripts/tune_e4_ac.py select    # sinh results/e4_ac_tuning/selected.json + e4_ac_eval.yaml
python scripts/run.py configs/experiments/e4_ac_eval.yaml --device cpu
python scripts/analyze_e4_ac.py
```
Các ô baseline và `neutral_matched` của lưới chính **không chạy lại**: chúng trùng hash với
`results/e3_success_signal` và được đọc từ đó.

### E4 — phân tích gộp (Holm trên 4 ý tưởng × 3 môi trường = 12 phép kiểm)
```
python scripts/analyze_e4_merged.py    # -> results/e4_merged/analysis.{md,json}
```
Kế hoạch ban đầu có 15 phép kiểm; Ac1+Ac2 là tuỳ chọn và không được chạy nên còn 12.

### Demo (viết mới, **chưa được chạy thử**)
```
OMP_NUM_THREADS=2 python scripts/demo.py --env "evenly spaced" --alpha 0.1 --beta 0.05
```
Chạy bốn luật (không coupling, `success`, `neutral_matched`, `fermi_ema`) với R = 50, N = 100,
in bảng F_lock / F_ok / t90 và lưu vào `results/demo/<thời gian>/`. Mới chỉ qua kiểm tra tĩnh
(`ruff`, `py_compile`). `--env` chấp nhận `"near zero"`, `"evenly spaced"`, `"near one"`.
Tham số Ac1 lấy từ `results/e4_ac_tuning/selected.json` khi có ô khớp (α ∈ {0,05; 0,1},
β ∈ {0,05; 0,2}), nếu không dùng mặc định η = 0,2, s = 30.

## 3. Những điều cần biết khi đọc `meta.json` và kết quả

1. **`git_dirty`**: các ô E0 ghi `git_sha = unknown` (chưa có git lúc chạy). Một số ô E1 và các ô
   E2, E2d, E3, E4 ghi `git_dirty = true` dù mã mô phỏng đã commit trước khi chạy; có hai nguyên
   nhân: file phân tích hoặc kết quả chưa theo dõi lúc chạy, và một lỗi trong `io._git_state`
   (chạy `git status` từ `src/hivemind`, nên loại trừ `:!results` không có tác dụng). Lỗi đã sửa
   ở commit `618a42c`; chỉ các lần chạy sau đó mới ghi đúng. Mã mô phỏng `src/` tương ứng với
   từng nhánh được ghi trong các báo cáo `docs/04*.md`.
2. **Chạy song song**: E2, E2d, E3, E4 do các agent chạy trong git worktree riêng, mỗi agent một
   tiến trình tính toán, 1–2 luồng; sau đó nhánh được gộp vào `main`. Hash cấu hình của E0–E3
   không đổi sau khi gộp (160 cấu hình E0–E3 được kiểm bằng hash; một ô E1 cho `f_lock` giống từng
   bit khi chạy lại trên mã đã gộp).
3. **Bẫy khi chờ tiến trình**: vòng lặp `while pgrep -f "<lệnh của chính nó>"` tự khớp với shell
   chạy nó và không bao giờ thoát. Hãy chờ theo PID (`wait $PID`, `kill -0 $PID`).
4. **Không có script phân tích cho E1b**, và E4 smoke (`e4_smoke.yaml`) ghi ra ngoài repo nên
   không có thư mục kết quả tương ứng.
5. Số trong báo cáo `docs/04*.md` do các agent ghi; các con số này chưa được kiểm lại từng số
   khi viết tài liệu này.
