"""Stage 4 - recovery fine-tuning (Section IV-C) for one compressed model.

1. Load the FP32 checkpoint (FP32 master weights) and apply the assignment: 2:4 masks on
   sparse layers, INT8 fake quantization on INT8 layers.
2. Fine-tune for one epoch on the SST-2 training split (minus the calibration and
   sensitivity subsets) with mixed precision: autocast + gradient (loss) scaling.
   The 2:4 masks stay FIXED (Mishra et al.): masked gradients are zeroed and masked
   weights are reset to zero after every optimizer step. INT8 layers train with
   fake quantization in the forward pass (quantization-aware training, Wu et al.).
3. Convert to FP16, recalibrate INT8 activation ranges and weight scales.
4. Report validation accuracy before and after, and save a checkpoint for the benchmarks.

    python 07_stage4_recover.py --kind uniform_fp16_24
    python 07_stage4_recover.py --kind uniform_int8
    python 07_stage4_recover.py --kind adaptive
    python 07_stage4_recover.py --kind uniform_int8_24
    python 07_stage4_recover.py --kind fp16_ft          # control: same epoch, no compression
"""
import time

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from accel import config as C
from accel.assign import apply_assignment, get_assignment, make_variant
from accel.evaluate import evaluate
from accel.model import load_model
from accel.pipeline import DataContext, get_act_amax
from accel.quant import QuantLinear, calibrate_activation_amax
from accel.utils import base_parser, free_memory, save_json, setup


def main():
    p = base_parser(__doc__)
    p.add_argument("--kind", default="adaptive",
                   choices=["fp16_ft", "uniform_fp16_24", "uniform_int8", "uniform_int8_24", "adaptive"],
                   help="fp16_ft fine-tunes the uncompressed FP16 model as a training control")
    p.add_argument("--epochs", type=float, default=C.FT_EPOCHS)
    p.add_argument("--lr", type=float, default=C.FT_LR)
    p.add_argument("--batch-size", type=int, default=C.FT_BATCH_SIZE)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (for quick tests)")
    args = p.parse_args()
    device, rdir = setup(args)
    use_amp = device.type == "cuda"

    tokenizer, model = load_model(args.model)
    data = DataContext(args, tokenizer, rdir)
    val_loader = data.validation_loader()

    # activation ranges from the FP16 reference model (the same ones Stage 2/3 used)
    ref16 = model.half().to(device)
    act_amax = get_act_amax(ref16, data, device, rdir, args.model)
    assignment = get_assignment(args.kind, ref16, rdir)
    before = evaluate(make_variant(ref16, assignment, act_amax), val_loader, device)
    print(f"[{args.kind}] validation accuracy before recovery: {before['accuracy']:.4f}")
    del ref16
    free_memory()

    # FP32 master weights for training
    tokenizer, model = load_model(args.model)
    model.to(device)
    apply_assignment(model, assignment, act_amax)
    masks = [(m.weight, m.weight_mask) for m in model.modules() if "weight_mask" in m._buffers]
    for w, mask in masks:
        w.register_hook(lambda g, mask=mask: g * mask.to(g.dtype))

    loader = data.finetune_loader(args.batch_size, seed=args.seed)
    steps = int(len(loader) * args.epochs)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p_ for n, p_ in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": C.FT_WEIGHT_DECAY},
        {"params": [p_ for n, p_ in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(C.FT_WARMUP_FRAC * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    step, t0, running, n_running = 0, time.time(), 0.0, 0
    while step < steps:
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs).logits
            loss = F.cross_entropy(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():                 # keep pruned weights exactly zero
                for w, mask in masks:
                    w.mul_(mask.to(w.dtype))
            running += loss.item()
            n_running += 1
            step += 1
            if step % 100 == 0 or step == steps:
                print(f"  step {step}/{steps}  train loss {running / n_running:.4f}  ({time.time() - t0:.0f} s)")
                running, n_running = 0.0, 0
            if step >= steps:
                break

    # back to FP16 for inference; recalibrate INT8 ranges on the fine-tuned weights
    model.eval()
    model.half()
    qnames = [n for n, m in model.named_modules() if isinstance(m, QuantLinear)]
    if qnames:
        new_amax = calibrate_activation_amax(model, qnames, data.calibration_loader(), device)
        for n in qnames:
            m = model.get_submodule(n)
            m.set_act_amax(new_amax[n])
            m.refresh_weight_scale()
    after = evaluate(model, val_loader, device)
    sens = evaluate(model, data.sensitivity_loader(), device)
    print(f"[{args.kind}] validation accuracy after recovery: {after['accuracy']:.4f} "
          f"(before {before['accuracy']:.4f})")

    ckpt_dir = rdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"assignment": assignment, "model": args.model,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
               ckpt_dir / f"{args.kind}.pt")
    save_json({"kind": args.kind, "steps": step, "epochs": args.epochs, "lr": args.lr,
               "validation_before": before, "validation_after": after, "sensitivity_after": sens,
               "train_seconds": time.time() - t0}, rdir / f"stage4_{args.kind}.json")


if __name__ == "__main__":
    main()
