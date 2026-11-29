"""Higher-level helpers that several scripts share: the data context and cached
activation-range calibration."""
from pathlib import Path

from .data import get_splits, load_sst2, make_loader
from .model import target_layers
from .quant import calibrate_activation_amax
from .utils import load_json, save_json
from . import config as C


class DataContext:
    """Holds the SST-2 splits and builds the loaders for the three subsets."""

    def __init__(self, args, tokenizer, results_dir):
        self.tokenizer = tokenizer
        self.train, self.validation = load_sst2(args.dataset)
        calib = getattr(args, "calib_size", C.CALIB_SIZE)
        sens = getattr(args, "sens_size", C.SENS_SIZE)
        self.splits = get_splits(self.train, results_dir, calib, sens)
        self.eval_bs = getattr(args, "eval_batch_size", 64)

    def validation_loader(self):
        return make_loader(self.tokenizer, self.validation, self.eval_bs)

    def sensitivity_loader(self):
        return make_loader(self.tokenizer, self.train.select(self.splits["sensitivity"]), self.eval_bs)

    def calibration_loader(self):
        # batch size 1 so padding never enters the activation statistics
        return make_loader(self.tokenizer, self.train.select(self.splits["calibration"]), 1)

    def finetune_loader(self, batch_size, seed=0):
        """Training split minus the calibration and sensitivity subsets."""
        held = set(self.splits["calibration"]) | set(self.splits["sensitivity"])
        keep = [i for i in range(len(self.train)) if i not in held]
        return make_loader(self.tokenizer, self.train.select(keep), batch_size, shuffle=True, seed=seed)


def get_act_amax(model, data, device, results_dir, model_name, recompute=False):
    """Activation ranges for all 72 target layers, calibrated once on the FP16 reference
    model and cached in results/act_amax.json."""
    path = Path(results_dir) / "act_amax.json"
    names = target_layers(model)
    if path.exists() and not recompute:
        cached = load_json(path)
        if (cached.get("model") == model_name and cached.get("calib_size") == len(data.splits["calibration"])
                and set(names) <= set(cached["amax"])):
            return cached["amax"]
    print(f"calibrating INT8 activation ranges on {len(data.splits['calibration'])} sentences ...")
    amax = calibrate_activation_amax(model, names, data.calibration_loader(), device)
    save_json({"model": model_name, "calib_size": len(data.splits["calibration"]),
               "percentile": C.CALIB_PERCENTILE, "amax": amax}, path)
    return amax
