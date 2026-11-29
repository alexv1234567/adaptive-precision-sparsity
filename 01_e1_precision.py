"""E1 - FP32 vs. FP16 (Section IV-E).

Three versions of the same checkpoint:
  fp32           weights stored in FP32, true FP32 math (TF32 disabled)
  fp32_autocast  weights stored in FP32, matmuls run in FP16 under torch.autocast
  fp16           weights converted to FP16 with model.half()
For each: validation accuracy, latency at batch sizes 1/8/32/128 with 128-token
inputs, allocated GPU memory and peak memory during inference.
Expected: Tensor Core speedup for both FP16 modes, memory saving only for fp16.
"""
import copy

from accel.bench import forward_fn, model_memory, time_fn
from accel.data import benchmark_inputs
from accel.evaluate import evaluate
from accel.model import load_model
from accel.pipeline import DataContext
from accel.utils import (base_parser, free_memory, print_table,
                         save_json, setup, software_info)

VARIANTS = [("fp32", False, False), ("fp32_autocast", False, True), ("fp16", True, False)]


def main():
    args = base_parser(__doc__).parse_args()
    device, rdir = setup(args)
    tokenizer, base = load_model(args.model)
    data = DataContext(args, tokenizer, rdir)
    val_loader = data.validation_loader()

    results = {"software": software_info(), "variants": {}}
    for name, to_half, autocast in VARIANTS:
        print(f"\n--- {name} ---")
        model = copy.deepcopy(base)
        if to_half:
            model.half()
        model.to(device)

        acc = evaluate(model, val_loader, device, autocast=autocast)
        mem = model_memory(model, benchmark_inputs(tokenizer, data.validation, 32, device),
                           device, autocast)
        lat = {}
        for bs in args.batch_sizes:
            inputs = benchmark_inputs(tokenizer, data.validation, bs, device)
            t = time_fn(forward_fn(model, inputs, autocast), device, args.warmup, args.iters)
            t["throughput_seq_per_s"] = bs / (t["median_ms"] / 1e3)
            lat[bs] = t
            print(f"  batch {bs:4d}: {t['median_ms']:.3f} ms  ({t['throughput_seq_per_s']:.0f} seq/s)")
        print(f"  val accuracy {acc['accuracy']:.4f}  loss {acc['loss']:.4f}  memory {mem}")
        if name == "fp32" and acc["accuracy"] < 0.5:
            print("WARNING: accuracy below 50% -- the checkpoint's label order may be flipped")
        results["variants"][name] = {"validation": acc, "memory": mem, "latency": lat}
        del model
        free_memory()

    rows = []
    ref = results["variants"]["fp32"]["latency"]
    for name, r in results["variants"].items():
        row = {"variant": name, "val_acc": r["validation"]["accuracy"],
               "alloc_MB": r["memory"]["allocated_mb"]}
        for bs in args.batch_sizes:
            row[f"bs{bs}_ms"] = r["latency"][bs]["median_ms"]
            row[f"bs{bs}_speedup"] = ref[bs]["median_ms"] / r["latency"][bs]["median_ms"]
        rows.append(row)
    print()
    print_table(rows, ["variant", "val_acc", "alloc_MB"] +
                [f"bs{b}_ms" for b in args.batch_sizes] + [f"bs{b}_speedup" for b in args.batch_sizes])
    save_json(results, rdir / "e1_precision.json")


if __name__ == "__main__":
    main()
