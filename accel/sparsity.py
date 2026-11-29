"""2:4 structured sparsity (Section III-C).

A weight matrix of nn.Linear has shape [out_features, in_features]. The 2:4 pattern is
taken along the input dimension (the GEMM reduction dimension K): in every group of 4
consecutive weights in a row, the 2 with the largest magnitude are kept. This is the
layout both PyTorch's semi-structured tensors and TensorRT expect.
"""
import torch
import torch.nn as nn


def mask_2of4(weight):
    """Boolean mask keeping the 2 largest-magnitude weights in every group of 4."""
    out_f, in_f = weight.shape
    assert in_f % 4 == 0, "in_features must be divisible by 4"
    groups = weight.detach().abs().reshape(out_f, in_f // 4, 4)
    keep = groups.topk(2, dim=-1).indices
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, keep, True)
    return mask.reshape(out_f, in_f)


def is_2of4(weight):
    """True if no group of 4 has more than 2 non-zeros."""
    out_f, in_f = weight.shape
    nnz = (weight.detach().reshape(out_f, in_f // 4, 4) != 0).sum(-1)
    return bool((nnz <= 2).all())


def apply_2of4(linear):
    """Prune a linear layer in place and remember the mask (needed to keep zeros fixed
    during the Stage 4 recovery fine-tuning)."""
    mask = mask_2of4(linear.weight)
    with torch.no_grad():
        linear.weight.mul_(mask.to(linear.weight.dtype))
    if "weight_mask" in linear._buffers:
        del linear._buffers["weight_mask"]
    linear.register_buffer("weight_mask", mask)
    return mask


def strip_masks(model):
    """Remove mask buffers (training-only) so they don't inflate memory measurements."""
    for m in model.modules():
        if "weight_mask" in m._buffers:
            del m._buffers["weight_mask"]


def cusparselt_available():
    try:
        return bool(torch.backends.cusparselt.is_available())
    except Exception:
        return False


def set_semi_structured_backend(backend="auto"):
    """PyTorch has two 2:4 backends: cuSPARSELt (default when available) and CUTLASS."""
    from torch.sparse import SparseSemiStructuredTensor
    if backend == "auto":
        backend = "cusparselt" if cusparselt_available() else "cutlass"
    SparseSemiStructuredTensor._FORCE_CUTLASS = (backend == "cutlass")
    return backend


def to_semi_structured(model, backend="auto"):
    """Replace every masked (2:4) FP16 linear weight with a compressed semi-structured
    tensor so the forward pass uses sparse Tensor Core kernels. INT8 (QuantLinear) layers
    are skipped: they are simulated and need TensorRT for real INT8 kernels.

    Returns (backend_used, converted_layer_names). Raises if the GPU/software stack does
    not support it -- callers catch this and record the error."""
    from torch.sparse import to_sparse_semi_structured
    from .quant import QuantLinear
    backend = set_semi_structured_backend(backend)
    converted = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and not isinstance(m, QuantLinear) and "weight_mask" in m._buffers:
            w = m.weight.detach()
            m.weight = nn.Parameter(to_sparse_semi_structured(w), requires_grad=False)
            del m._buffers["weight_mask"]
            converted.append(name)
    return backend, converted
