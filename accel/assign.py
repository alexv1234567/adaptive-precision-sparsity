"""Applying a per-layer configuration ("assignment") to a model (Section IV-B).

An assignment is a dict {layer_name: option} with option in
  fp16     - FP16 dense (the baseline; nothing changes)
  fp16_24  - FP16 with 2:4 sparsity
  int8     - INT8 dense (fake-quantized)
  int8_24  - 2:4 pruned, then INT8 fake-quantized
Layers missing from the dict stay fp16. Embeddings and the classifier are never changed.
"""
import copy
from pathlib import Path

import torch

from . import config as C
from .model import get_module, set_module, target_layers
from .quant import QuantLinear
from .sparsity import apply_2of4
from .utils import load_json


def apply_option(model, name, option, act_amax=None):
    module = get_module(model, name)
    if option.endswith("_24"):
        apply_2of4(module)
    if option.startswith("int8"):
        if act_amax is None or name not in act_amax:
            raise KeyError(f"no activation range for {name}; run calibration first")
        set_module(model, name, QuantLinear.from_linear(module, act_amax[name]))


def apply_assignment(model, assignment, act_amax=None):
    for name, option in assignment.items():
        if option != "fp16":
            apply_option(model, name, option, act_amax)
    return model


def make_variant(base, assignment, act_amax=None):
    """Copy of `base` with the assignment applied; `base` is left untouched."""
    return apply_assignment(copy.deepcopy(base), assignment, act_amax)


def uniform(names, option):
    return {n: option for n in names}


def storage_mb(model, assignment):
    """Theoretical storage of the target layers only (Table II), in MB (1e6 bytes)."""
    total = 0.0
    for name, option in assignment.items():
        total += get_module(model, name).weight.numel() * C.BYTES_PER_WEIGHT[option]
    return total / 1e6


def count_options(assignment):
    counts = {o: 0 for o in C.OPTIONS}
    for o in assignment.values():
        counts[o] = counts.get(o, 0) + 1
    return counts


def has_int8(assignment):
    return any(o.startswith("int8") for o in assignment.values())


def has_sparse(assignment):
    return any(o.endswith("_24") for o in assignment.values())


MODEL_KINDS = ["fp32", "fp16", "fp16_ft", "uniform_fp16_24", "uniform_int8", "uniform_int8_24", "adaptive"]
# fp16_ft: FP16 dense fine-tuned for the same one epoch as the compressed models (training control)


def get_assignment(kind, model, results_dir):
    """Assignment for one of the compared models."""
    names = target_layers(model)
    if kind == "fp32":
        return uniform(names, "fp32")
    if kind in ("fp16", "fp16_ft"):
        return uniform(names, "fp16")
    if kind == "uniform_fp16_24":
        return uniform(names, "fp16_24")
    if kind == "uniform_int8":
        return uniform(names, "int8")
    if kind == "uniform_int8_24":
        return uniform(names, "int8_24")
    path = Path(results_dir) / "assignments" / f"{kind}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run 06_stage3_assign.py first")
    return load_json(path)["assignment"]


def load_recovered(path, model_name, attn="sdpa"):
    """Rebuild a Stage-4 recovered model (FP16, on CPU) from its checkpoint."""
    from .model import load_model
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    tokenizer, model = load_model(model_name, attn=attn)
    model.half()
    dummy = {n: 1.0 for n in ckpt["assignment"]}
    apply_assignment(model, ckpt["assignment"], dummy)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return tokenizer, model, ckpt["assignment"]
