"""Stage 2b (optional) - Hessian-trace cross-check, after HAWQ-V2 (Section IV-C).

HAWQ-V2 estimates how sensitive a layer is from the curvature of the loss: the trace of
the Hessian of the loss with respect to that layer's weights. The trace is estimated with
Hutchinson's method:  Tr(H) ~= mean over random vectors v of  v^T H v,  where v has random
+-1 entries and H v is computed by differentiating the gradient a second time (no need
to ever form H). The predicted loss increase for perturbing W into W' is then
        Omega = (Tr(H) / n) * ||W' - W||^2
This script computes Omega for every layer and option and reports how well its ranking
agrees with the measured dL from Stage 2 (Spearman rank correlation).
"""
import numpy as np
import torch
import torch.nn.functional as F

from accel.model import get_module, load_model, short_name, target_layers
from accel.pipeline import DataContext
from accel.data import make_loader
from accel.quant import QMAX, QMIN, symmetric_scale
from accel.sparsity import mask_2of4
from accel.utils import base_parser, load_json, save_json, setup


def perturbed_weight(w, option):
    """W' for an option, using weight-only effects (activation quantization is ignored,
    as in HAWQ-V2)."""
    w2 = w.clone()
    if option.endswith("_24"):
        w2 = w2 * mask_2of4(w2)
    if option.startswith("int8"):
        scale = symmetric_scale(w2.abs().amax(dim=1))
        zp = torch.zeros(w2.shape[0], dtype=torch.int32, device=w2.device)
        w2 = torch.fake_quantize_per_channel_affine(w2, scale, zp, 0, QMIN, QMAX)
    return w2


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = base_parser(__doc__)
    p.add_argument("--num-sentences", type=int, default=256, help="sentences from the sensitivity subset")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--probes", type=int, default=16, help="Hutchinson random vectors per batch")
    args = p.parse_args()
    device, rdir = setup(args)

    tokenizer, model = load_model(args.model, attn="eager")   # eager attention supports double backward
    model.float().to(device)
    names = target_layers(model)
    data = DataContext(args, tokenizer, rdir)
    subset = data.train.select(data.splits["sensitivity"][:args.num_sentences])
    loader = make_loader(tokenizer, subset, args.batch_size)

    for prm in model.parameters():
        prm.requires_grad_(False)
    params = [get_module(model, n).weight for n in names]
    for prm in params:
        prm.requires_grad_(True)

    trace = torch.zeros(len(params), dtype=torch.float64)
    count = 0
    for bi, batch in enumerate(loader):
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        loss = F.cross_entropy(model(**inputs).logits, labels)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        for _ in range(args.probes):
            vs = [torch.randint_like(prm, 2) * 2 - 1 for prm in params]       # Rademacher +-1
            hvs = torch.autograd.grad(grads, params, grad_outputs=vs, retain_graph=True)
            for i, (v, hv) in enumerate(zip(vs, hvs)):
                trace[i] += (v * hv).sum().item()
            count += 1
        print(f"  batch {bi + 1}/{len(loader)} done")
        del grads, loss
    trace /= count

    out = {"num_sentences": args.num_sentences, "probes_per_batch": args.probes, "layers": {}}
    options = ["fp16_24", "int8", "int8_24"]
    for i, n in enumerate(names):
        w = params[i].detach()
        avg_trace = trace[i].item() / w.numel()
        out["layers"][n] = {"short": short_name(n), "trace": trace[i].item(), "avg_trace": avg_trace,
                            "omega": {o: avg_trace * (perturbed_weight(w, o) - w).pow(2).sum().item()
                                      for o in options}}

    s2_path = rdir / "stage2_sensitivity.json"
    if s2_path.exists():
        s2 = load_json(s2_path)
        out["spearman_vs_measured"] = {}
        for o in options:
            if o in s2["results"]:
                measured = [s2["results"][o][n]["delta_loss"] for n in names]
                predicted = [out["layers"][n]["omega"][o] for n in names]
                out["spearman_vs_measured"][o] = spearman(predicted, measured)
        print("Spearman rank correlation, Hessian prediction vs measured dL:",
              out["spearman_vs_measured"])
    else:
        print("run 03_stage2_sensitivity.py to compare against measured sensitivity")

    top = sorted(out["layers"].items(), key=lambda kv: kv[1]["avg_trace"], reverse=True)[:8]
    print("highest average Hessian trace:", ", ".join(v["short"] for _, v in top))
    save_json(out, rdir / "stage2b_hessian.json")


if __name__ == "__main__":
    main()
