"""Run the pipeline in order. Extra arguments (e.g. --results myrun) are passed to every step.

    python run.py phase1     environment check, E1, E2, E3 (2:4 sensitivity), E4
    python run.py stage2     full Stage 2 (adds INT8 options) + optional Hessian check
    python run.py stage3     greedy assignment over the eps_L sweep
    python run.py stage4     recovery fine-tuning of uniform 2:4, uniform INT8, adaptive
    python run.py final      PyTorch benchmark of all five models
    python run.py tensorrt   TensorRT benchmark of all five models (optional)
    python run.py figures    figures + LaTeX tables
    python run.py all        everything except tensorrt and the Hessian
"""
import subprocess
import sys
import time

PHASES = {
    "phase1": [["00_env_check.py"], ["01_e1_precision.py"], ["02_e2_uniform_sparsity.py"],
               ["03_stage2_sensitivity.py", "--options", "fp16_24"], ["04_e4_sparse_gemm.py"]],
    "stage2": [["03_stage2_sensitivity.py"]],
    "hessian": [["05_stage2b_hessian.py"]],
    "stage3": [["06_stage3_assign.py"]],
    "stage4": [["07_stage4_recover.py", "--kind", k] for k in ("uniform_fp16_24", "uniform_int8", "adaptive")],
    "final": [["08_final_benchmark.py"]],
    "tensorrt": [["09_tensorrt_bench.py"]],
    "figures": [["10_make_figures.py"]],
}
PHASES["all"] = (PHASES["phase1"] + PHASES["stage2"] + PHASES["stage3"] + PHASES["stage4"]
                 + PHASES["final"] + PHASES["figures"])


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in PHASES:
        print(__doc__)
        sys.exit(1)
    extra = sys.argv[2:]
    for step in PHASES[sys.argv[1]]:
        cmd = [sys.executable] + step + extra
        print(f"\n>>> {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd)
        print(f"<<< {step[0]} finished in {time.time() - t0:.0f} s (exit code {rc})", flush=True)
        if rc != 0 and step[0] not in ("04_e4_sparse_gemm.py", "00_env_check.py"):
            sys.exit(rc)


if __name__ == "__main__":
    main()
