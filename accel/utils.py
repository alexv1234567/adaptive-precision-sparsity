"""Command-line arguments, device setup and small helpers shared by all scripts."""
import argparse
import gc
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch

from . import config as C


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=C.MODEL_NAME, help="Hugging Face model id or local folder")
    p.add_argument("--dataset", default=C.DATASET,
                   help="Hugging Face dataset id, or a local folder with train.jsonl and validation.jsonl")
    p.add_argument("--results", default="results", help="output folder")
    p.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    p.add_argument("--seed", type=int, default=0)
    # every script accepts the same options so run.py can pass them to all steps
    add_bench_args(p)
    add_subset_args(p)
    return p


def add_bench_args(p):
    p.add_argument("--batch-sizes", type=int, nargs="+", default=C.BATCH_SIZES)
    p.add_argument("--warmup", type=int, default=C.WARMUP_ITERS)
    p.add_argument("--iters", type=int, default=C.TIMED_ITERS)
    return p


def add_subset_args(p):
    p.add_argument("--calib-size", type=int, default=C.CALIB_SIZE)
    p.add_argument("--sens-size", type=int, default=C.SENS_SIZE)
    p.add_argument("--eval-batch-size", type=int, default=64)
    return p


def setup(args):
    """Seed everything, pick the device, create the results folder, and force true FP32.

    TF32 is disabled so the "FP32" baseline really is FP32 and is not silently run on
    Tensor Cores in TF32.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type != "cuda":
        print("WARNING: running on CPU. Timing, memory and sparse-kernel results are not "
              "meaningful; use this only to check that the code runs.")
    rdir = Path(args.results)
    rdir.mkdir(parents=True, exist_ok=True)
    return device, rdir


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"saved {path}")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def software_info():
    import transformers
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
        })
    return info


def print_table(rows, columns):
    """Print a list of dicts as an aligned text table."""
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4g}"
        return "-" if v is None else str(v)
    widths = [max(len(c), *(len(fmt(r.get(c))) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(fmt(r.get(c)).ljust(w) for c, w in zip(columns, widths)))
