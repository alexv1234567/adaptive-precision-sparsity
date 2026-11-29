"""SST-2 data: loading, the three disjoint subsets, and data loaders (Section IV-A).

calibration subset  - 512 training sentences, INT8 activation ranges only
sensitivity subset  - 2,000 different training sentences, all layer decisions
validation set      - the official 872 sentences, final accuracy only
"""
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from . import config as C
from .utils import load_json, save_json


def load_sst2(source=C.DATASET):
    """Return (train, validation) splits. `source` can also be a local folder holding
    train.jsonl and validation.jsonl with "sentence" and "label" fields (offline use)."""
    p = Path(source)
    if p.is_dir():
        ds = load_dataset("json", data_files={"train": str(p / "train.jsonl"),
                                              "validation": str(p / "validation.jsonl")})
    else:
        ds = load_dataset(source, "sst2")
    return ds["train"], ds["validation"]


def get_splits(train, results_dir, calib_size=C.CALIB_SIZE, sens_size=C.SENS_SIZE,
               seed=C.SPLIT_SEED):
    """Pick the calibration and sensitivity subsets once and save their indices so every
    script uses exactly the same sentences."""
    path = Path(results_dir) / "splits.json"
    if path.exists():
        s = load_json(path)
        if (s["seed"] == seed and s["train_size"] == len(train)
                and len(s["calibration"]) == calib_size and len(s["sensitivity"]) == sens_size):
            return s
        print("splits.json does not match the requested sizes; regenerating")
    perm = np.random.default_rng(seed).permutation(len(train))
    s = {
        "seed": seed,
        "train_size": len(train),
        "calibration": perm[:calib_size].tolist(),
        "sensitivity": perm[calib_size:calib_size + sens_size].tolist(),
    }
    assert not set(s["calibration"]) & set(s["sensitivity"]), "subsets must be disjoint"
    save_json(s, path)
    return s


def make_loader(tokenizer, ds, batch_size, shuffle=False, pad_to_max=False, seed=0,
                max_len=C.MAX_LEN):
    """Tokenize once and return a DataLoader of dicts with input_ids, attention_mask,
    token_type_ids and labels. Dynamic padding (pad to the longest sentence in the batch)
    is used for accuracy/loss; pad_to_max gives fixed 128-token batches."""
    sentences = list(ds["sentence"])
    labels = [int(x) for x in ds["label"]]
    enc = tokenizer(sentences, truncation=True, max_length=max_len)
    keys = list(enc.keys())
    examples = [{**{k: enc[k][i] for k in keys}, "labels": labels[i]} for i in range(len(labels))]
    collator = DataCollatorWithPadding(
        tokenizer,
        padding="max_length" if pad_to_max else "longest",
        max_length=max_len if pad_to_max else None,
        return_tensors="pt",
    )
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collator,
                      generator=gen)


def benchmark_inputs(tokenizer, ds, batch_size, device, max_len=C.MAX_LEN):
    """A fixed batch of real validation sentences padded to exactly 128 tokens, used for
    latency/energy measurements so every configuration sees identical input shapes."""
    sentences = [ds[i % len(ds)]["sentence"] for i in range(batch_size)]
    enc = tokenizer(sentences, padding="max_length", truncation=True, max_length=max_len,
                    return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}
