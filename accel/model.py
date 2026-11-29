"""Loading the checkpoint and locating the 72 target linear layers (Section IV-A)."""
import re

import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config as C

# query, key, value, attention output, FFN up (intermediate), FFN down (output) in each block
TARGET_RE = re.compile(
    r"^bert\.encoder\.layer\.(\d+)\."
    r"(attention\.self\.(query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)$"
)

SHORT = {
    "attention.self.query": "Q",
    "attention.self.key": "K",
    "attention.self.value": "V",
    "attention.output.dense": "AttnOut",
    "intermediate.dense": "FFN1",
    "output.dense": "FFN2",
}
LAYER_TYPES = ["Q", "K", "V", "AttnOut", "FFN1", "FFN2"]


def load_model(name=C.MODEL_NAME, attn="sdpa"):
    """Load tokenizer and FP32 model on the CPU, in eval mode.

    attn="eager" is used for ONNX export and for the Hessian (double backward), which the
    fused SDPA attention kernels do not support."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(name, attn_implementation=attn)
    except (TypeError, ValueError):
        model = AutoModelForSequenceClassification.from_pretrained(name)
    model.eval()
    return tokenizer, model


def target_layers(model):
    """Names of the encoder linear layers that receive a per-layer configuration."""
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and TARGET_RE.match(n)]
    if len(names) != 72:
        print(f"note: found {len(names)} target layers (BERT-base has 72)")
    return names


def short_name(name):
    m = TARGET_RE.match(name)
    return f"L{m.group(1)}.{SHORT[m.group(2)]}" if m else name


def layer_type(name):
    return SHORT[TARGET_RE.match(name).group(2)]


def block_index(name):
    return int(TARGET_RE.match(name).group(1))


def get_module(model, name):
    return model.get_submodule(name)


def set_module(model, name, new):
    parent_name, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent_name), child, new)
