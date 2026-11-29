"""INT8 simulated ("fake") quantization and percentile calibration (Section III-B).

Affine quantization (Jacob et al.):  q = clamp(round(r / S) + Z, qmin, qmax).
Here it is symmetric (Z = 0), as TensorRT requires:
  * weights:     one scale per output channel,  S_c = max|W_c| / 127
  * activations: one scale per tensor,          S   = amax / 127, where amax is the
                 99.99th percentile of |x| measured on the calibration subset.

Fake quantization rounds values to the INT8 grid and immediately multiplies back by S,
so the model sees exactly the INT8 rounding error while still running in floating point.
It gives the INT8 accuracy, not INT8 speed or storage. When exported to ONNX, these ops
become QuantizeLinear/DequantizeLinear pairs, which TensorRT turns into real INT8 kernels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .model import get_module

QMIN, QMAX = -128, 127   # INT8 range accepted by the ONNX exporter; scales use 127 (symmetric)


def symmetric_scale(amax):
    return amax.clamp(min=1e-8) / 127.0


class QuantLinear(nn.Linear):
    """nn.Linear whose input activation and weight pass through INT8 fake quantization.
    Subclassing nn.Linear keeps parameter names identical, so state dicts stay compatible."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias)
        self.register_buffer("w_scale", torch.ones(out_features))
        self.register_buffer("a_amax", torch.tensor(1.0))
        # stored directly (not computed in forward) so ONNX export sees a constant scale,
        # which TensorRT requires for Q/DQ layers
        self.register_buffer("a_scale", torch.ones(1))

    @classmethod
    def from_linear(cls, linear, a_amax):
        q = cls(linear.in_features, linear.out_features, linear.bias is not None)
        q = q.to(device=linear.weight.device, dtype=linear.weight.dtype)
        q.weight = linear.weight          # share the existing parameters
        q.bias = linear.bias
        if "weight_mask" in linear._buffers:
            q.register_buffer("weight_mask", linear.weight_mask)
        q.set_act_amax(a_amax)
        q.refresh_weight_scale()
        q.train(linear.training)
        return q

    @torch.no_grad()
    def set_act_amax(self, amax):
        self.a_amax.fill_(float(amax))
        self.a_scale.fill_(max(float(amax), 1e-8) / 127.0)

    @torch.no_grad()
    def refresh_weight_scale(self):
        self.w_scale.copy_(symmetric_scale(self.weight.detach().float().abs().amax(dim=1)))

    def forward(self, x):
        w = self.weight.float()
        if self.training:   # weights change during recovery fine-tuning
            w_scale = symmetric_scale(w.detach().abs().amax(dim=1))
            self.w_scale.copy_(w_scale)
        else:
            w_scale = self.w_scale.float()
        w_zp = torch.zeros(w.shape[0], dtype=torch.int32, device=w.device)
        w_q = torch.fake_quantize_per_channel_affine(w, w_scale, w_zp, 0, QMIN, QMAX)

        a_scale = self.a_scale.float()
        a_zp = torch.zeros(1, dtype=torch.int32, device=x.device)
        x_q = torch.fake_quantize_per_tensor_affine(x.float(), a_scale, a_zp, QMIN, QMAX)

        bias = None if self.bias is None else self.bias.float()
        return F.linear(x_q, w_q, bias).to(x.dtype)


@torch.no_grad()
def calibrate_activation_amax(model, layer_names, loader, device,
                              percentile=C.CALIB_PERCENTILE, bins=C.CALIB_BINS):
    """Percentile calibration of the input range of each layer.

    Pass 1 records max|x| per layer; pass 2 builds a histogram of |x| on [0, max] and
    returns the value below which `percentile`% of entries fall. Clipping the rare
    outliers keeps the INT8 step size small for the bulk of the values.
    Use batch_size=1 so padding tokens never enter the statistics."""
    model.eval()
    maxes = {n: 0.0 for n in layer_names}
    hists = {}

    def run(hook_fn):
        handles = [get_module(model, n).register_forward_hook(
            lambda mod, inp, out, n=n: hook_fn(n, inp[0])) for n in layer_names]
        try:
            for batch in loader:
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                model(**inputs)
        finally:
            for h in handles:
                h.remove()

    def record_max(n, x):
        maxes[n] = max(maxes[n], float(x.detach().abs().max()))

    def record_hist(n, x):
        h = torch.histc(x.detach().abs().float(), bins=bins, min=0.0, max=max(maxes[n], 1e-8))
        hists[n] = h if n not in hists else hists[n] + h

    run(record_max)
    run(record_hist)

    amax = {}
    for n in layer_names:
        h = hists[n]
        cdf = h.cumsum(0) / h.sum().clamp(min=1)
        idx = int(torch.searchsorted(cdf, torch.tensor(percentile / 100.0, device=cdf.device)))
        amax[n] = (min(idx, bins - 1) + 1) * max(maxes[n], 1e-8) / bins
    return amax
