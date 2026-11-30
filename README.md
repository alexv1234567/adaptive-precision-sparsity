# Layer-Adaptive Precision and Sparsity — implementation

Code for every experiment in the progress report: E1–E4, Stages 1–4, the final
benchmark, plus the optional Hessian cross-check and TensorRT benchmark. Everything runs
on one RTX 5080 Laptop GPU.

**Testing so far:** the whole pipeline was run end to end on a CPU with a tiny random
BERT and synthetic data, so the logic, file formats and figures are checked. The ONNX
export was also checked: Q/DQ nodes are present, all scales are constants, and outputs
match PyTorch. Anything that needs the GPU has **not** been run yet: 2:4 sparse kernels,
CUDA timing, memory, power, and TensorRT. Your first GPU run may hit version-specific
errors. Save the full output (see "Keep logs") so it can be fixed or documented.

---

## 1. Setup on the RTX 5080 laptop (WSL2, recommended)

Don't use the Mac. It has no NVIDIA GPU, so nothing here would be measured.

1. **Windows:** update the NVIDIA driver (any current Game Ready or Studio driver).
   Don't install a separate Linux driver inside WSL.
2. **PowerShell (as administrator):** `wsl --install -d Ubuntu-24.04`, then reboot.
3. **Ubuntu terminal:**
   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-pip unzip
   nvidia-smi                       # must list the RTX 5080 Laptop GPU
   cp /mnt/c/Users/<you>/Downloads/accel_project.zip ~ && cd ~ && unzip accel_project.zip && cd accel_project
   python3 -m venv .venv && source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8+ build
   pip install -r requirements.txt
   ```
4. **VS Code:** install the "WSL" extension in Windows VS Code, then run `code .` from the
   Ubuntu terminal inside the project folder.
5. **Power:** plug the laptop in and use the same performance power mode for every run
   (Section IV-E).

Native Windows (no WSL) should also work for everything except possibly the 2:4 kernels.
`00_env_check.py` tells you within a minute whether they work.

## 2. Run order

| Step | Command | Report section | What it produces |
|---|---|---|---|
| 0 | `python 00_env_check.py` | II, V | GPU properties (SM count, compute capability), whether 2:4 kernels work with cuSPARSELt / CUTLASS |
| E1 | `python 01_e1_precision.py` | IV-E | FP32 vs FP32+autocast vs FP16 weights: accuracy, latency, memory |
| E2 | `python 02_e2_uniform_sparsity.py` | IV-E | Accuracy after pruning all 72 layers to 2:4, no retraining |
| E3 | `python 03_stage2_sensitivity.py --options fp16_24` | IV-E, IV-C | ΔL for each layer pruned alone (72 runs) |
| E4 | `python 04_e4_sparse_gemm.py` | IV-E | Dense vs 2:4 GEMM speed on BERT's 3 shapes × 4 batch sizes |
| Stage 2 | `python 03_stage2_sensitivity.py` | IV-C | Adds the INT8 and INT8 2:4 options (216 runs in total) |
| Stage 2b (optional) | `python 05_stage2b_hessian.py` | IV-C | HAWQ-V2 Hessian-trace ranking vs. measured ΔL |
| Stage 3 | `python 06_stage3_assign.py` | IV-C | Greedy assignment for each ε_L, verification, undo; writes `assignments/adaptive.json` |
| Stage 4 | `python 07_stage4_recover.py --kind uniform_fp16_24` (repeat with `uniform_int8`, `adaptive`) | IV-C | Recovery fine-tune, before/after accuracy, checkpoint |
| Final | `python 08_final_benchmark.py` | IV-E | All 7 models in PyTorch (latency only for non-INT8 models) |
| TensorRT (optional) | `python 09_tensorrt_bench.py` | IV-E, V | All 7 models as TensorRT engines, with layer-by-layer inspection |
| Figures | `python 10_make_figures.py` | — | `results/figures/*.png/.pdf` and `tables.tex` for LaTeX |

Shortcuts: `python run.py phase1` (steps 0–E4), then `stage2`, `stage3`, `stage4`,
`final`, `figures`, or `python run.py all`. `python run.py hessian` and
`python run.py tensorrt` run the optional steps.

**For the progress report, `phase1` is enough:** E1–E4 give the "Initial Results"
tables and figures.

Rough run time on the 5080 (estimates, not measured): phase 1 ≈ 10–15 min including
downloads; Stage 2 ≈ 5–10 min; Stage 3 ≈ 5 min; each Stage 4 run ≈ 5–15 min; final
benchmark ≈ 5–10 min; TensorRT ≈ 15–30 min.

### Keep logs (needed if something fails)
```bash
mkdir -p logs
python run.py phase1 2>&1 | tee logs/phase1_$(date +%F).log
pip list > logs/pip_list.txt
```
If a step fails, the log, the library versions and `results/env.json` give you
everything needed for a "what was tried → what happened → diagnosis" paragraph.

## 3. Outputs (`results/`)

| File | Contents |
|---|---|
| `env.json` | GPU name, compute capability, SM count, CUDA/PyTorch versions, 2:4 backend test results |
| `splits.json` | Indices of the 512 calibration and 2,000 sensitivity sentences (fixed seed) |
| `act_amax.json` | INT8 activation range per layer (99.99th percentile) |
| `e1_precision.json`, `e2_uniform_sparsity.json`, `e4_sparse_gemm.json` | Phase-1 results |
| `stage2_sensitivity.json` | ΔL and Δaccuracy for every layer × option |
| `stage3_assign.json`, `assignments/*.json` | ε_L sweep and the chosen per-layer assignment |
| `stage4_*.json`, `checkpoints/*.pt` | Recovery results and recovered models |
| `final_benchmark.json`, `tensorrt_bench.json`, `tensorrt/*` | Final comparisons, TensorRT layer reports and build logs |
| `figures/` | Report-ready figures and LaTeX tables |

## 4. How each part works

- **Data (`accel/data.py`):** SST-2 from Hugging Face. The 512-sentence calibration
  subset and the 2,000-sentence sensitivity subset are drawn once from the training
  split, are disjoint, and are saved to `splits.json`. The 872-sentence validation set is
  used only to report accuracy.
- **Target layers (`accel/model.py`):** 12 blocks × {Q, K, V, attention output, FFN1,
  FFN2} = 72 `nn.Linear` layers. Embeddings and the classifier are never changed.
- **2:4 sparsity (`accel/sparsity.py`):** in each group of 4 consecutive weights along the
  input dimension, keep the 2 largest by magnitude. Masked weights are numerically
  identical to what the sparse kernel computes, so accuracy is measured with masks.
  `to_semi_structured()` swaps in PyTorch's compressed tensor only when timing.
- **INT8 (`accel/quant.py`):** `QuantLinear` fake-quantizes the input (per-tensor scale
  = amax/127) and the weight (per-output-channel scale = max|W_c|/127). Values are rounded
  to the INT8 grid and scaled back, so the model shows INT8 accuracy but not INT8 speed.
  Exported to ONNX, these become Q/DQ nodes that TensorRT runs as real INT8.
- **Calibration:** pass 1 finds max|x| for each layer; pass 2 builds a histogram of |x|.
  amax is the 99.99th percentile, so rare outliers don't stretch the INT8 step size.
- **Stage 2:** change one layer, measure the loss increase on the sensitivity subset,
  repeat. Loss is used instead of accuracy because it changes smoothly. A 1-point
  accuracy change is only ~9 validation sentences.
- **Stage 3 (greedy):** start from all-FP16. Repeatedly take the change with the best
  "MB saved per unit of ΔL" that still fits the budget ε_L. Then measure the real combined
  model against two separate criteria: ΔL ≤ ε_L, and accuracy within 1 point. If either
  fails, undo the latest changes until both pass. Run for several ε_L values and keep the
  smallest passing model.
- **Stage 4:** one epoch of FP16 mixed-precision training (autocast + GradScaler, FP32
  master weights). After every step, pruned weights are reset to zero and their gradients
  are masked, so the 2:4 pattern stays fixed. INT8 layers train with fake quantization in
  the loop (QAT). INT8 ranges are recalibrated at the end.
- **Benchmarks (`accel/bench.py`):** CUDA events, 50 warm-up and 200 timed iterations,
  median, with 128-token inputs. Energy: `nvidia-smi` power sampled every 100 ms during a
  5-second run, × time per batch ÷ batch size. TF32 is disabled so FP32 really is FP32.

## 5. Troubleshooting

- **No 2:4 backend works in `00_env_check.py`:** this is the Section V risk. E4 and the
  sparse latency in the final benchmark will show the error. Accuracy and storage results
  still hold. Try `09_tensorrt_bench.py` (TensorRT's sparse path), or report 2:4 speedup
  as theoretical.
- **E1 accuracy far below 50%:** the checkpoint's label order would be flipped. The script
  prints a warning. Expected accuracy is in the low 90s.
- **Energy shows "not available":** the laptop doesn't report power through `nvidia-smi`.
  Energy is then omitted (Section IV-E).
- **Out of memory at batch 128 in FP32:** close other GPU programs, or drop 128 with
  `--batch-sizes 1 8 32`.
- **TensorRT reports one big "ForeignNode" layer:** TensorRT fused the encoder (Myelin),
  so per-layer precision is hidden. The script saves the raw layer JSON and the builder's
  "sparse" log lines. Report what they show.
- **Every script accepts:** `--results DIR` (keep separate runs apart), `--device cpu`,
  `--batch-sizes`, `--warmup`, `--iters`, `--sens-size`, `--calib-size`.
