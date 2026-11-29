"""E4 - 2:4 sparse kernel microbenchmark (Section IV-E).

Times dense FP16 vs. 2:4 sparse FP16 matrix multiplies on BERT's three linear-layer
shapes, with M = batch_size x 128 tokens rows of input, for batch sizes 1/8/32/128.
Answers two questions: do the 2:4 kernels run on this GPU, and are they actually faster
than dense (and how does that change with batch size)? Both PyTorch backends are tried.
"""
import torch
import torch.nn.functional as F

from accel import config as C
from accel.bench import time_fn
from accel.sparsity import cusparselt_available, mask_2of4, set_semi_structured_backend
from accel.utils import base_parser, print_table, save_json, setup, software_info

# (out_features, in_features) of nn.Linear.weight
SHAPES = {
    "QKV/AttnOut 768x768": (768, 768),
    "FFN1 768->3072": (3072, 768),
    "FFN2 3072->768": (768, 3072),
}


def main():
    p = base_parser(__doc__)
    p.add_argument("--backends", nargs="+", default=["cusparselt", "cutlass"])
    args = p.parse_args()
    device, rdir = setup(args)
    if device.type != "cuda":
        raise SystemExit("E4 needs a CUDA GPU (2:4 sparse kernels do not exist on CPU).")
    from torch.sparse import to_sparse_semi_structured

    results = {"software": software_info(), "tokens_per_sequence": C.MAX_LEN, "runs": []}
    rows = []
    for backend in args.backends:
        if backend == "cusparselt" and not cusparselt_available():
            print("skipping cuSPARSELt: not available in this PyTorch build")
            continue
        set_semi_structured_backend(backend)
        for shape_name, (out_f, in_f) in SHAPES.items():
            torch.manual_seed(0)
            w = torch.randn(out_f, in_f, dtype=torch.float16, device=device)
            w = w * mask_2of4(w)
            try:
                w_sparse = to_sparse_semi_structured(w)
            except Exception as e:
                print(f"[{backend}] {shape_name}: conversion failed: {e}")
                results["runs"].append({"backend": backend, "shape": shape_name, "error": str(e)})
                continue
            for bs in args.batch_sizes:
                m = bs * C.MAX_LEN
                x = torch.randn(m, in_f, dtype=torch.float16, device=device)
                run = {"backend": backend, "shape": shape_name, "batch_size": bs, "M": m,
                       "N": out_f, "K": in_f}
                try:
                    ref = F.linear(x, w)
                    out = F.linear(x, w_sparse)
                    run["relative_error"] = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                    dense = time_fn(lambda: F.linear(x, w), device, args.warmup, args.iters)
                    sparse = time_fn(lambda: F.linear(x, w_sparse), device, args.warmup, args.iters)
                    run.update({"dense_ms": dense["median_ms"], "sparse_ms": sparse["median_ms"],
                                "speedup": dense["median_ms"] / sparse["median_ms"],
                                "dense_tflops": 2 * m * out_f * in_f / dense["median_ms"] / 1e9})
                except Exception as e:
                    run["error"] = f"{type(e).__name__}: {e}"
                results["runs"].append(run)
                rows.append(run)

    print_table(rows, ["backend", "shape", "batch_size", "dense_ms", "sparse_ms", "speedup",
                       "relative_error", "error"])
    save_json(results, rdir / "e4_sparse_gemm.json")


if __name__ == "__main__":
    main()
