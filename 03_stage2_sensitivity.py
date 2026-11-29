"""Stage 2 - per-layer sensitivity profiling (Section IV-C). E3 is the 2:4 part of it.

For every target layer l and every non-baseline option c, change ONLY that layer and
measure the increase in mean cross-entropy loss on the 2,000-sentence sensitivity subset:
        dL_l(c) = L(model with layer l set to c) - L0
72 layers x 3 options = 216 evaluations. Loss is used instead of accuracy because it
changes continuously; accuracy is recorded too, for reference.

    python 03_stage2_sensitivity.py --options fp16_24          # E3 only (72 runs)
    python 03_stage2_sensitivity.py                            # full Stage 2 (216 runs)
Results from separate runs are merged into results/stage2_sensitivity.json.
"""
import time

from accel import config as C
from accel.assign import make_variant
from accel.evaluate import evaluate
from accel.model import get_module, load_model, short_name, target_layers
from accel.pipeline import DataContext, get_act_amax
from accel.utils import base_parser, load_json, save_json, setup


def main():
    p = base_parser(__doc__)
    p.add_argument("--options", nargs="+", default=C.NON_BASELINE_OPTIONS,
                   choices=C.NON_BASELINE_OPTIONS)
    args = p.parse_args()
    device, rdir = setup(args)
    tokenizer, base = load_model(args.model)
    base.half().to(device)
    names = target_layers(base)
    data = DataContext(args, tokenizer, rdir)
    sens_loader = data.sensitivity_loader()

    ref = evaluate(base, sens_loader, device)
    print(f"reference (FP16 dense): loss L0 = {ref['loss']:.5f}, accuracy = {ref['accuracy']:.4f}")
    act_amax = None
    if any(o.startswith("int8") for o in args.options):
        act_amax = get_act_amax(base, data, device, rdir, args.model)

    out_path = rdir / "stage2_sensitivity.json"
    out = {"results": {}}
    if out_path.exists():
        prev = load_json(out_path)
        if prev.get("model") == args.model and prev.get("sens_size") == args.sens_size:
            out = prev
    out.update({
        "model": args.model, "sens_size": args.sens_size, "reference": ref,
        "layers": [{"name": n, "short": short_name(n),
                    "shape": list(get_module(base, n).weight.shape),
                    "numel": get_module(base, n).weight.numel()} for n in names],
    })

    total, done, t0 = len(names) * len(args.options), 0, time.time()
    for option in args.options:
        res = {}
        for name in names:
            variant = make_variant(base, {name: option}, act_amax)
            r = evaluate(variant, sens_loader, device)
            del variant
            res[name] = {"loss": r["loss"], "accuracy": r["accuracy"],
                         "delta_loss": r["loss"] - ref["loss"],
                         "delta_acc": r["accuracy"] - ref["accuracy"]}
            done += 1
            if done % 12 == 0 or done == total:
                print(f"  {done}/{total} evaluations  ({time.time() - t0:.0f} s)")
        out["results"][option] = res

        ranked = sorted(res.items(), key=lambda kv: kv[1]["delta_loss"], reverse=True)
        print(f"\n{option}: most sensitive layers (dL in nats/sentence)")
        for n, r in ranked[:8]:
            print(f"  {short_name(n):12s} dL = {r['delta_loss']:+.5f}   dAcc = {100 * r['delta_acc']:+.2f} pts")
        print(f"{option}: least sensitive: " +
              ", ".join(f"{short_name(n)} ({r['delta_loss']:+.4f})" for n, r in ranked[-5:]))

    save_json(out, out_path)


if __name__ == "__main__":
    main()
