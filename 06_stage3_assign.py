"""Stage 3 - budgeted per-layer assignment (Section IV-C, Equation 3).

    minimize   sum_l C_l(c_l)      subject to   sum_l dL_l(c_l) <= eps_L

C_l(c) is the theoretical weight storage of layer l under option c (Table II) and dL_l(c)
is the measured loss increase from Stage 2 (negative values are clamped to 0 so noise
can't "pay" for other changes). eps_L is a cross-entropy tolerance in nats/sentence.

Greedy solver: start with every layer at FP16 dense; repeatedly apply the single change
with the largest storage saving per unit of added loss that still fits in eps_L.

Verification: the combined model is measured on the sensitivity subset against two
SEPARATE criteria -- (1) measured loss increase <= eps_L, and (2) accuracy within 1
percentage point of the reference. If either fails, changes are undone in reverse order
until both pass. The solver runs for several eps_L values and the most compressed
passing assignment becomes results/assignments/adaptive.json.
"""
from accel import config as C
from accel.assign import count_options, make_variant, storage_mb, uniform
from accel.evaluate import evaluate
from accel.model import get_module, load_model, short_name, target_layers
from accel.pipeline import DataContext, get_act_amax
from accel.utils import base_parser, load_json, print_table, save_json, setup


def greedy(names, options, cost, dl, eps):
    current = {n: "fp16" for n in names}
    total, moves = 0.0, []
    while True:
        best = None
        for n in names:
            cur = current[n]
            for o in options:
                saving = cost[n][cur] - cost[n][o]
                if o == cur or saving <= 0:
                    continue
                extra = dl[n][o] - dl[n][cur]
                if total + extra > eps + 1e-12:
                    continue
                ratio = saving / max(extra, 1e-12)
                key = (ratio, saving)
                if best is None or key > best[0]:
                    best = (key, n, o, extra)
        if best is None:
            return current, total, moves
        _, n, o, extra = best
        moves.append((n, current[n], o))
        current[n] = o
        total += extra


def main():
    p = base_parser(__doc__)
    p.add_argument("--eps", type=float, nargs="+", default=C.EPS_L_SWEEP,
                   help="cross-entropy tolerances eps_L to try (nats/sentence)")
    p.add_argument("--acc-tolerance", type=float, default=C.ACC_TOLERANCE)
    args = p.parse_args()
    device, rdir = setup(args)

    s2 = load_json(rdir / "stage2_sensitivity.json")
    options = [o for o in C.NON_BASELINE_OPTIONS if o in s2["results"]]
    missing = set(C.NON_BASELINE_OPTIONS) - set(options)
    if missing:
        print(f"WARNING: Stage 2 has no results for {sorted(missing)}; they are excluded")
    options = ["fp16"] + options

    tokenizer, base = load_model(args.model)
    base.half().to(device)
    names = target_layers(base)
    data = DataContext(args, tokenizer, rdir)
    sens_loader = data.sensitivity_loader()
    act_amax = get_act_amax(base, data, device, rdir, args.model) if any(o.startswith("int8") for o in options) else None

    numel = {n: get_module(base, n).weight.numel() for n in names}
    cost = {n: {o: numel[n] * C.BYTES_PER_WEIGHT[o] for o in options} for n in names}
    dl = {n: {o: (0.0 if o == "fp16" else max(0.0, s2["results"][o][n]["delta_loss"])) for o in options}
          for n in names}

    ref = evaluate(base, sens_loader, device)
    print(f"reference: L0 = {ref['loss']:.5f}, accuracy = {ref['accuracy']:.4f}")

    def check(assignment, eps):
        r = evaluate(make_variant(base, assignment, act_amax), sens_loader, device)
        d_loss = r["loss"] - ref["loss"]
        ok_loss = d_loss <= eps
        ok_acc = r["accuracy"] >= ref["accuracy"] - args.acc_tolerance
        return r, d_loss, ok_loss and ok_acc, ok_loss, ok_acc

    sweep = []
    for eps in args.eps:
        assignment, predicted, moves = greedy(names, options, cost, dl, eps)
        n_moves = len(moves)
        r, d_loss, ok, ok_loss, ok_acc = check(assignment, eps)
        undone = 0
        while not ok and moves:
            n, prev, _ = moves.pop()
            assignment[n] = prev
            undone += 1
            r, d_loss, ok, ok_loss, ok_acc = check(assignment, eps)
        entry = {
            "eps_L": eps, "predicted_delta_loss": predicted, "measured_delta_loss": d_loss,
            "accuracy": r["accuracy"], "accuracy_drop_points": 100 * (ref["accuracy"] - r["accuracy"]),
            "loss_criterion": ok_loss, "accuracy_criterion": ok_acc, "passed": ok,
            "moves": n_moves, "undone": undone,
            "storage_mb": storage_mb(base, assignment), "counts": count_options(assignment),
            "assignment": dict(assignment),
        }
        sweep.append(entry)
        print(f"eps_L={eps:<6} moves={n_moves:3d} undone={undone:3d} storage={entry['storage_mb']:.1f} MB "
              f"dL={d_loss:+.4f} acc_drop={entry['accuracy_drop_points']:+.2f} pts "
              f"{'PASS' if ok else 'FAIL'}  {entry['counts']}")

    passed = [e for e in sweep if e["passed"]]
    if not passed:
        raise SystemExit("no eps_L value produced a passing assignment; try smaller --eps values")
    best = min(passed, key=lambda e: e["storage_mb"])
    print(f"\nselected eps_L = {best['eps_L']}: {best['storage_mb']:.1f} MB "
          f"(FP16 dense = {storage_mb(base, uniform(names, 'fp16')):.1f} MB)")
    print_table([{"layer": short_name(n), "option": o} for n, o in best["assignment"].items() if o != "fp16"][:24],
                ["layer", "option"])

    adir = rdir / "assignments"
    save_json({"eps_L": best["eps_L"], "storage_mb": best["storage_mb"], "counts": best["counts"],
               "assignment": best["assignment"]}, adir / "adaptive.json")
    for kind, opt in [("uniform_fp16_24", "fp16_24"), ("uniform_int8", "int8")]:
        a = uniform(names, opt)
        save_json({"storage_mb": storage_mb(base, a), "assignment": a}, adir / f"{kind}.json")
    save_json({"reference": ref, "options": options, "sweep": sweep, "selected_eps_L": best["eps_L"]},
              rdir / "stage3_assign.json")


if __name__ == "__main__":
    main()
