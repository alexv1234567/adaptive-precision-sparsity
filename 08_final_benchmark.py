"""Final comparison in PyTorch (Section IV-E).

Seven models: FP32, FP16, FP16 fine-tuned one epoch (control), uniform FP16 2:4, uniform INT8,
uniform INT8 2:4, adaptive. Stage-4 recovered
checkpoints are used when they exist (otherwise the assignment is applied without
recovery, and the output says so).

Metrics: validation accuracy, theoretical storage of the 72 target layers (Table II),
measured allocated GPU memory, latency and throughput at batch sizes 1/8/32/128, and
energy per inference.

Backend consistency (Section IV-E): INT8 here is simulated, so it has no real INT8 speed.
Latency/energy are therefore reported in PyTorch ONLY for models without INT8 layers;
for a latency comparison across all models use 09_tensorrt_bench.py, which builds
every model with the same backend (TensorRT).
"""
import copy

import torch

from accel.assign import (MODEL_KINDS, get_assignment, has_int8, has_sparse, load_recovered,
                          make_variant, storage_mb)
from accel.bench import forward_fn, measure_energy, model_memory, time_fn
from accel.data import benchmark_inputs
from accel.evaluate import evaluate
from accel.model import load_model
from accel.pipeline import DataContext, get_act_amax
from accel.sparsity import strip_masks, to_semi_structured
from accel.utils import (base_parser, free_memory, print_table,
                         save_json, setup, software_info)


def build(kind, base, args, rdir, device, data):
    """Returns (model on device, assignment, recovered flag)."""
    if kind == "fp32":
        model = copy.deepcopy(base).to(device)
        return model, get_assignment(kind, model, rdir), None
    if kind == "fp16":
        model = copy.deepcopy(base).half().to(device)
        return model, get_assignment(kind, model, rdir), None
    ckpt = rdir / "checkpoints" / f"{kind}.pt"
    if ckpt.exists():
        _, model, assignment = load_recovered(ckpt, args.model)
        return model.to(device), assignment, True
    ref = copy.deepcopy(base).half().to(device)
    assignment = get_assignment(kind, ref, rdir)
    act_amax = get_act_amax(ref, data, device, rdir, args.model) if has_int8(assignment) else None
    model = make_variant(ref, assignment, act_amax)
    del ref
    return model, assignment, False


def benchmark_one(kind, base, args, rdir, device, data, tokenizer, val_loader):
    """Benchmark one model. Kept in its own function so that every reference to the
    model (including the timing closures) is released when it returns; otherwise the
    previous model stays on the GPU and inflates the next model's memory reading."""
    try:
        model, assignment, recovered = build(kind, base, args, rdir, device, data)
    except FileNotFoundError as e:
        print(f"skipped: {e}")
        return None
    r = {"recovered": recovered, "target_storage_mb": storage_mb(model, assignment),
         "validation": evaluate(model, val_loader, device)}

    # which kernels will actually run
    int8, sparse = has_int8(assignment), has_sparse(assignment)
    r["kernels"] = "dense"
    if sparse and not int8:
        if device.type == "cuda":
            trial = copy.deepcopy(model)
            try:
                backend, converted = to_semi_structured(trial, args.sparse_backend)
                model = trial
                r["kernels"] = f"2:4 semi-structured ({backend}, {len(converted)} layers)"
                try:
                    r["validation_with_sparse_kernels"] = evaluate(model, val_loader, device)
                except Exception as e:
                    r["validation_with_sparse_kernels"] = f"failed: {type(e).__name__}: {e}"
            except Exception as e:
                del trial
                r["kernels"] = f"dense (2:4 conversion failed: {type(e).__name__}: {e})"
        else:
            r["kernels"] = "dense (no CUDA)"
    strip_masks(model)
    free_memory()

    r["memory"] = model_memory(model, benchmark_inputs(tokenizer, data.validation, 32, device), device)
    if int8:
        r["latency"] = "n/a: INT8 is simulated in PyTorch; use 09_tensorrt_bench.py"
        r["memory"]["note"] = "INT8 layers are simulated and stored as FP16"
    else:
        r["latency"], r["energy"] = {}, {}
        for bs in args.batch_sizes:
            inputs = benchmark_inputs(tokenizer, data.validation, bs, device)
            fn = forward_fn(model, inputs)
            t = time_fn(fn, device, args.warmup, args.iters)
            t["throughput_seq_per_s"] = bs / (t["median_ms"] / 1e3)
            r["latency"][bs] = t
            if args.energy_seconds > 0:
                r["energy"][bs] = measure_energy(fn, device, bs, args.energy_seconds)
            e = r["energy"].get(bs, {})
            print(f"  batch {bs:4d}: {t['median_ms']:.3f} ms, {t['throughput_seq_per_s']:.0f} seq/s"
                  + (f", {1e3 * e['joules_per_inference']:.2f} mJ/inference" if e.get("available") else ""))
    print(f"  val acc {r['validation']['accuracy']:.4f}  kernels: {r['kernels']}  "
          f"recovered: {recovered}  memory: {r['memory']}")
    return r


def main():
    p = base_parser(__doc__)
    p.add_argument("--models", nargs="+", default=MODEL_KINDS, choices=MODEL_KINDS)
    p.add_argument("--energy-seconds", type=float, default=5.0, help="0 disables energy measurement")
    p.add_argument("--sparse-backend", default="auto", choices=["auto", "cusparselt", "cutlass"])
    args = p.parse_args()
    device, rdir = setup(args)
    tokenizer, base = load_model(args.model)
    data = DataContext(args, tokenizer, rdir)
    val_loader = data.validation_loader()

    results = {"software": software_info(), "models": {}}
    for kind in args.models:
        print(f"\n=== {kind} ===")
        free_memory()
        leftover = torch.cuda.memory_allocated() / 1e6 if device.type == "cuda" else 0.0
        if leftover > 20:
            print(f"  WARNING: {leftover:.0f} MB already allocated before building this model")
        r = benchmark_one(kind, base, args, rdir, device, data, tokenizer, val_loader)
        if r is not None:
            r["allocated_before_build_mb"] = leftover
            results["models"][kind] = r
        free_memory()

    rows = []
    for kind, r in results["models"].items():
        row = {"model": kind, "val_acc": r["validation"]["accuracy"], "storage_MB": r["target_storage_mb"],
               "alloc_MB": r["memory"]["allocated_mb"], "recovered": r["recovered"]}
        if isinstance(r["latency"], dict):
            for bs in args.batch_sizes:
                row[f"bs{bs}_ms"] = r["latency"][bs]["median_ms"]
        rows.append(row)
    print()
    print_table(rows, ["model", "val_acc", "storage_MB", "alloc_MB", "recovered"] +
                [f"bs{b}_ms" for b in args.batch_sizes])
    save_json(results, rdir / "final_benchmark.json")


if __name__ == "__main__":
    main()
