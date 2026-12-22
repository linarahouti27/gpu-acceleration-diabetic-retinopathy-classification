# GPU Acceleration of a Diabetic Retinopathy Classification Pipeline

Engineering project, 2nd year, ENSIAS (Université Mohammed V de Rabat): GPU programming and
performance optimization. Supervised by **Pr Noureddine Kerzazi**.

We profiled a CPU pipeline that grades diabetic retinopathy (five classes) on fundus photographs,
found where it loses its time, then redesigned and accelerated it on the GPU without losing
classification quality, following the loop **profile, hypothesize, optimize, validate,
re-profile**.

- **Final report:** [`report/final_report.pdf`](report/final_report.pdf) (source: [`report/final_report.md`](report/final_report.md))
- **Project brief:** [`Project_GPU_Acceleration_2026_V1.pdf`](Project_GPU_Acceleration_2026_V1.pdf), step-by-step tasks in [`ASSIGNMENTS.md`](ASSIGNMENTS.md)
- **Lab notebook** (every experiment: question, prediction, result, decision): [`docs/lab_notebook.md`](docs/lab_notebook.md)

## Team

| | Member | Main parts |
|---|---|---|
| P1 | Fatima Zahra Bensaid | CPU baseline, profiling runs, all official measurements on the RTX 3050 laptop |
| P2 | Ghita Touil | data loading: decoded-image cache, DataLoader options, CUDA prefetcher; figures and tables |
| P3 | Inès Maach | GPU preprocessing (CLAHE, crop, normalization, augmentation), mixed precision, `channels_last` |
| P4 | Lina Rahouti | GPU filters and custom Numba CUDA kernel, model redesign (ResNet-18) and experiments, GPU profiling |

## Results at a glance

All official numbers come from one laptop (Intel i5-13420H, RTX 3050 6 GB Laptop GPU, 8 GB RAM,
Windows 11). Steady epoch = mean of epochs 1 to 4, training + validation.

| Configuration | Model | Steady epoch | Speedup | Test macro-F1 |
|---|---|---|---|---|
| CPU baseline (3 runs) | reference CNN | 105.9 ± 5.8 s | 1× | 0.288 |
| Baseline on GPU, unchanged pipeline | reference CNN | 55.9 s | 1.9× | — |
| Optimized pipeline | reference CNN | 3.57 s | **29.7×** | — |
| **Final** (3 runs) | ResNet-18 | **6.18 ± 0.02 s** | **17.1×** | **0.518** |

- **Principal bottleneck:** image loading (decoding the full-resolution photos at every epoch) was
  63.5% of a baseline epoch, and the GPU was idle 88.7% of the time.
- **Largest gain:** the decoded-image cache. Removing it makes the optimized epoch 16 to 21 times
  slower. The GPU alone, without the redesign, gives only 1.9×.
- **Main negative result:** `channels_last` made ResNet-18 6.3× slower on this GPU (slow
  half-precision batch-norm kernels in cuDNN), so it is off in the final configuration.
- **Quality:** test macro-F1 rose from 0.288 to 0.518 thanks to the pretrained ResNet-18. The
  performance optimizations do not change quality beyond the seed-to-seed noise.

## Repository layout

```
configs/         baseline.yaml, optimized.yaml, final_resnet18.yaml, exp_*.yaml (one change each)
src/             data loading and cache, CPU and GPU preprocessing, filters (PyTorch and Numba),
                 models, training, evaluation, CUDA prefetcher
benchmarks/      profiling (cProfile, PyTorch profiler), stage, end-to-end and micro-benchmarks
tests/           CPU/GPU equivalence, data pipeline and preprocessing tests
scripts/         dataset preparation, environment record, figures, report PDF, progress check
results/         one folder per run (history.json, metrics.json, resources.csv), CSV benchmarks,
                 profiler summaries, figures/; results/colab_t4/ holds exploratory Colab drafts
docs/            lab notebook, design proposal, pipeline diagram, checklist
report/          final report (Markdown and PDF), assets/ (logos)
environment/     environment.yml, hardware_software.md (Table 1)
```

## Environment setup

Official measurements: Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19,
NumPy 2.5.4, on an RTX 3050 6 GB Laptop GPU with 8 GB of RAM (`environment/hardware_software.md`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1                     # Linux/macOS: source .venv/bin/activate
# NVIDIA GPU: install the CUDA build of PyTorch first (plain pip is CPU-only on Windows)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Conda users (Linux): `conda env create -f environment/environment.yml`, activate it, then run the
`pip install torch torchvision --index-url ...` line above.

Without CUDA the code runs on the CPU and the GPU tests are skipped. Reproducing the GPU results
needs an NVIDIA GPU.

## Dataset

FDR26 (Zenodo [10.5281/zenodo.20605487](https://doi.org/10.5281/zenodo.20605487), CC-BY-4.0).

```powershell
python scripts/prepare_fdr26.py --download
```

This creates `data/dr_dataset/<grade 0-4>/<patient>_<index>.<ext>`. The text before the last `_`
is the patient id; `split_by_patient` keeps each patient in one split. To use another location,
change `data.root` in the configs.

The archive contains **2,999 images** (one image listed in the metadata is missing), and the five
grades are **not balanced** (504 / 701 / 583 / 632 / 579 images), so macro-F1 is the main quality
metric. The fixed patient-level split gives 2,116 training, 425 validation and 458 test images.

## Reproducing the results

The first GPU run builds the decoded-image cache in `data/cache/` (about 451 MB, built once).

| Step | Command |
|---|---|
| CPU baseline | `python src/train_cpu.py` |
| Baseline on the GPU (device effect) | `python src/train.py --config configs/baseline.yaml --device cuda --run baseline_gpu --monitor` |
| Optimized pipeline (reference CNN) | `python src/train.py --config configs/optimized.yaml --device cuda --run optimized --monitor` |
| Ablation, one optimization off | `python src/train.py --config configs/exp_<name>_off.yaml --device cuda --run exp_<name>_off` (`cache`, `amp`, `gpupre`, `channelslast`, `prefetchgpu`) |
| Redesign experiments | `python src/train.py --config configs/exp_<name>.yaml --device cuda --run exp_<name>` |
| Final model, 3 seeds | `python src/train.py --config configs/final_resnet18.yaml --device cuda --run final_r1`, then `exp_final_seed43.yaml` (`final_r2`) and `exp_final_seed44.yaml` (`final_r3`) |
| Test-set evaluation (once) | `python src/evaluate.py --config configs/final_resnet18.yaml --run final_r1 --device cuda` |
| Profile the baseline (CPU) | `python benchmarks/profile_baseline.py` |
| GPU profile | `python benchmarks/profile_gpu.py --config configs/optimized.yaml --out results/<name>` |
| Stage timings (Table 2) | `python benchmarks/benchmark_stages.py --n 64` |
| End-to-end protocol | `python benchmarks/benchmark_end_to_end.py --epochs 2 --repeats 3` |
| Figures and tables | `python scripts/make_figures.py` |
| Report PDF | `python scripts/build_report.py` (needs pandoc, Node.js Playwright, pypdf, reportlab) |
| Tests | `python -m pytest tests -v` |
| Environment record | `python scripts/record_env.py` |

Outputs: `results/<run>/history.json`, `results/<run>/metrics.json`,
`results/<run>/resources.csv` (with `--monitor`), `checkpoints/<run>/best.pt`.

Measurement conditions for comparable numbers: laptop plugged in, the same power mode, no other
program running. Each GPU timing is synchronized with `torch.cuda.synchronize()` (see
`src/utils.py`, `GpuTimer`).

## Known compatibility issues

- **Numba CUDA kernel (`src/filters_numba.py`):** the built-in CUDA target of `numba` failed to compile
  the kernel on Windows ("Signature mismatch"), and `numba-cuda` 0.30.4 refers to `np.row_stack`,
  removed in NumPy 2.5. The file puts `np.row_stack` back before importing Numba, but the kernel still
  did not run on the official laptop: its results come from Colab (Tesla T4). Without Numba, the
  benchmark skips that row and the test is skipped.
- **`torch.compile`** needs Triton, which is not available on Windows: `src/train.py` skips it there.
- **Memory limits on an 8 GB RAM / 6 GB GPU laptop:** 4 DataLoader workers with batch 64 ran out of
  RAM, and batch 128 ran out of GPU memory. The configs use 2 workers and batch 32.
- **Windows DataLoader workers** start with `spawn`: transforms must be picklable (classes, no
  lambdas), and the first epoch pays the worker start-up.
- **`channels_last` with ResNet-18** (AMP, cuDNN 9.19, RTX 3050) was 6.3x slower, because of slow
  half-precision batch-norm kernels: it is off in `configs/final_resnet18.yaml`.

## Notes

- This is an educational benchmark, not a diagnostic tool.
- `python scripts/progress.py` checks that no `TODO(A<n>.<m>)` step of the assignment is left.
