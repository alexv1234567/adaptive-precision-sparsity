"""Step 0 - environment check (Section II and the "Software support" risk in Section V).

Confirms the GPU's reported properties (name, compute capability, SM count, memory),
the PyTorch/CUDA build, whether nvidia-smi can read power, and -- the key question --
whether PyTorch's 2:4 semi-structured sparse matmul actually runs on this GPU with each
of its two backends (cuSPARSELt and CUTLASS), and gives correct results.
"""
import shutil
import subprocess
import traceback

import torch
import torch.nn.functional as F

from accel.bench import _power_field
from accel.sparsity import cusparselt_available, mask_2of4, set_semi_structured_backend
from accel.utils import base_parser, save_json, setup, software_info


def test_semi_structured(backend):
    """Run one 2:4 sparse GEMM with BERT's FFN-up shape and compare it with dense."""
    from torch.sparse import to_sparse_semi_structured
    try:
        set_semi_structured_backend(backend)
        w = torch.randn(3072, 768, dtype=torch.float16, device="cuda")
        w = w * mask_2of4(w)
        x = torch.randn(1024, 768, dtype=torch.float16, device="cuda")
        y_dense = F.linear(x, w)
        y_sparse = F.linear(x, to_sparse_semi_structured(w))
        torch.cuda.synchronize()
        rel_err = ((y_sparse.float() - y_dense.float()).norm() / y_dense.float().norm()).item()
        return {"ok": rel_err < 1e-2, "relative_error": rel_err}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=3)}


def main():
    args = base_parser(__doc__).parse_args()
    device, rdir = setup(args)
    info = software_info()

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["total_memory_gb"] = props.total_memory / 1e9
        info["arch_list"] = torch.cuda.get_arch_list()
        cc = (props.major, props.minor)
        info["meets_2of4_requirement_cc_8_0"] = cc >= (8, 0)
        info["build_includes_this_arch"] = f"sm_{props.major}{props.minor}" in info["arch_list"]
        info["cusparselt_available"] = cusparselt_available()
        try:
            info["cusparselt_version"] = torch.backends.cusparselt.version()
        except Exception:
            info["cusparselt_version"] = None
        info["semi_structured_cusparselt"] = (test_semi_structured("cusparselt")
                                              if info["cusparselt_available"] else
                                              {"ok": False, "error": "cuSPARSELt not available in this build"})
        info["semi_structured_cutlass"] = test_semi_structured("cutlass")

    if shutil.which("nvidia-smi"):
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit",
                            "--format=csv,noheader"], capture_output=True, text=True)
        info["nvidia_smi"] = q.stdout.strip()
    info["power_field"] = _power_field()

    print("\n=== Environment ===")
    for k, v in info.items():
        if k not in ("arch_list",):
            if isinstance(v, dict):
                v = {kk: vv for kk, vv in v.items() if kk != "traceback"}
            print(f"{k:32s} {v}")
    if torch.cuda.is_available():
        ok = [b for b in ("cusparselt", "cutlass") if info[f"semi_structured_{b}"]["ok"]]
        print("\n2:4 sparse kernels working with:", ok or "NONE -> use the TensorRT fallback (Section V)")
        if info["sm_count"] != 60:
            print(f"note: GPU reports {info['sm_count']} SMs (the report derived 60 from 7,680 CUDA cores)")
    save_json(info, rdir / "env.json")


if __name__ == "__main__":
    main()
