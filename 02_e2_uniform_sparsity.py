"""E2 - uniform 2:4 sparsity without retraining (Section IV-E).

All 72 target layers are pruned by magnitude (2 of every 4 weights kept) and the model is
re-evaluated with no fine-tuning. A noticeable accuracy drop is expected; it measures the
gap that the Stage 4 recovery fine-tuning (Mishra et al.) has to close.
"""
from accel.assign import make_variant, storage_mb, uniform
from accel.evaluate import evaluate
from accel.model import get_module, load_model, target_layers
from accel.pipeline import DataContext
from accel.sparsity import is_2of4
from accel.utils import base_parser, print_table, save_json, setup


def main():
    args = base_parser(__doc__).parse_args()
    device, rdir = setup(args)
    tokenizer, base = load_model(args.model)
    base.half().to(device)
    names = target_layers(base)
    data = DataContext(args, tokenizer, rdir)
    val_loader, sens_loader = data.validation_loader(), data.sensitivity_loader()

    rows, results = [], {}
    for label, option in [("fp16_dense", "fp16"), ("fp16_2of4_uniform", "fp16_24")]:
        assignment = uniform(names, option)
        model = make_variant(base, assignment)
        if option == "fp16_24":
            assert all(is_2of4(get_module(model, n).weight) for n in names), "2:4 pattern check failed"
        val = evaluate(model, val_loader, device)
        sens = evaluate(model, sens_loader, device)
        results[label] = {"validation": val, "sensitivity": sens,
                          "target_storage_mb": storage_mb(model, assignment)}
        rows.append({"model": label, "val_acc": val["accuracy"], "val_loss": val["loss"],
                     "sens_acc": sens["accuracy"], "sens_loss": sens["loss"],
                     "storage_MB": results[label]["target_storage_mb"]})
        del model

    d, s = results["fp16_dense"], results["fp16_2of4_uniform"]
    results["drop"] = {
        "validation_accuracy_points": 100 * (d["validation"]["accuracy"] - s["validation"]["accuracy"]),
        "sensitivity_loss_increase": s["sensitivity"]["loss"] - d["sensitivity"]["loss"],
    }
    print_table(rows, ["model", "val_acc", "val_loss", "sens_acc", "sens_loss", "storage_MB"])
    print(f"\nvalidation accuracy drop: {results['drop']['validation_accuracy_points']:.2f} points")
    save_json(results, rdir / "e2_uniform_sparsity.json")


if __name__ == "__main__":
    main()
