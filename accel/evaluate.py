"""Accuracy and mean cross-entropy loss over a data loader."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, loader, device, autocast=False):
    """Returns {"loss": mean cross-entropy in nats per sentence, "accuracy", "n"}.

    autocast=True runs eligible ops in FP16 while weights stay stored in FP32
    (the "FP32 weights under autocast" mode of E1)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=autocast and device.type == "cuda"):
            logits = model(**inputs).logits
        logits = logits.float()
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
        n += labels.numel()
    return {"loss": total_loss / n, "accuracy": correct / n, "n": n}
