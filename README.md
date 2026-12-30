# HiveMind-Hybrid

[**Mô phỏng trực tuyến**](https://tienledaithandong.github.io/hivemind-hybrid/) · [Đối chiếu 358 dòng kết quả](https://tienledaithandong.github.io/hivemind-hybrid/#ket-qua) · [Hướng dẫn sử dụng](WEBSITE.md) · [Kiểm chứng](verification/README.md)

## Chạy mô phỏng

Sau khi cài các thư viện của dự án, chạy `python web.py --open` để mở ứng dụng cục bộ. Xem [ba ví dụ trong mục 5.8](WEBSITE.md#chạy-lại-ba-ví-dụ-trong-mục-58) để chụp màn hình và kiểm tra từng lượt bằng PyTorch.

GitHub Pages phục vụ các tệp tĩnh ở thư mục gốc. Mã giao diện nằm trong `studio/`, mã mô phỏng Python nằm trong `src/hivemind/`. Lệnh `python build_pages.py dist` dựng bản web riêng trong `dist/`.

Kho của nhóm lưu [kết quả thực nghiệm](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/tree/main/results) và [dữ liệu đối chiếu](https://github.com/Roy-pham-102/DATH_HiveMindHybrid/tree/main/verification) của cả 358 dòng.

Does imitation coupling act as variance reduction (an "effective batch size" B_eff)
against lock-in of Cross-Learning populations? Baseline: `update_policy_hybrid` of
[HiveMindRL](../HiveMindRL), re-implemented as a vectorised, reproducible simulator.

## Reading guide

1. `docs/02_weakness_analysis.md`: the problem. Why the baseline locks in on a wrong arm.
2. `docs/03_experiment_plan.md`: hypotheses H1-H5 and experiments E0-E4.
3. `docs/04a` to `04e3`: what each experiment did and found. E4 is where the improved
   method (Fermi imitation on an EMA value, `fermi_ema`) comes from.
4. `docs/05_related_work.md`: related work.
5. `docs/06_guide_for_reproduce.md`: how to reproduce the results.

## Install

Local (Python >= 3.10):

    uv venv .venv && source .venv/bin/activate
    uv pip install -e ".[dev]"

Colab: torch is preinstalled, so do **not** install requirements from the old repo.

    !git clone <this repo> && cd HiveMind-Hybrid
    !pip install -q -e . tensorboard pyyaml

## Run an experiment

    python scripts/run.py configs/experiments/e0_reproduce.yaml   # one YAML = one experiment
    python scripts/check_e0.py                                    # E0 gate (non-zero exit on failure)
    tensorboard --logdir runs                                     # curves + HPARAMS

Finished configurations (same config hash) are skipped, so an interrupted session can be
restarted. `--force` recomputes, `--only NAME ...` selects configs, `--device cpu|cuda`.

## Interactive simulator

    python scripts/serve_sim.py        # open http://localhost:8765  (--port to change)

Bees are agents (`N`) and nests are arms (`A`). Pick an algorithm per panel (baseline B,
pure CL, Fermi + EMA `fermi_ema`, MCL, `neutral_matched`, Hu1, Hu2), or compare two with the
same seed. Controls: number of bees and nests, `alpha`, `beta`, `gap`, `theta`, seed,
algorithm parameters, preset; Run (one step per 500 ms by default), Step, Back.
Only the standard library is used for the web layer. Code: `src/hivemind/simulator.py`
(session and undo history), `src/hivemind/sim_service.py`, `scripts/serve_sim.py`, `app/`.
The server keeps a single shared session, so use one browser tab.

## Where things go

    runs/<exp_id>/<name>__<hash>/            TensorBoard events
    results/<exp_id>/<name>__<hash>/         config.yaml  meta.json  metrics.json
                                             per_run.npz  curves.npz
    results/<exp_id>/summary.csv             one row per configuration

`per_run.npz` keeps the per-run metrics so any statistic or paired test can be recomputed
without re-simulating. `meta.json` records git sha, library versions and device.

## Add a new rule (Open/Closed)

1. Subclass `CouplingRule` / `RLRule` / `PartnerSampler` / `Schedule`.
2. Decorate with `@COUPLINGS.register("my_rule")` (etc.) and import it in the package `__init__`.
3. Use `coupling: {name: my_rule, params: {...}}` in a YAML. `Population` is untouched.

## Develop

    pytest -q          # unit + invariant tests
    ruff check . && ruff format --check .
