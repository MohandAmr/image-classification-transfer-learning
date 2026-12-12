"""Evaluate a checkpoint on the test split: accuracy, worst classes, most common
confusions and training curves.

    python evaluate.py checkpoints/resnet18.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from classifier.data import get_datasets, make_loader  # noqa: E402
from classifier.engine import accuracy, confusion_matrix, per_class_accuracy, predict  # noqa: E402
from classifier.model import build_model  # noqa: E402


def plot_history(history_path: Path, out_path: Path) -> None:
    h = json.loads(history_path.read_text())
    x = range(1, len(h) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, [r["train_acc"] for r in h], label="train")
    ax.plot(x, [r["val_acc"] for r in h], label="validation")
    switch = next((i for i, r in enumerate(h, 1) if r["stage"] == "finetune"), None)
    if switch:
        ax.axvline(switch - 0.5, color="grey", ls="--", lw=1, label="start fine-tuning")
    ax.set(xlabel="epoch", ylabel="accuracy", title="Training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--data", default="flowers102")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    classes = ckpt["classes"]
    model = build_model(len(classes), ckpt["backbone"], pretrained=False, freeze_backbone=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    _, _, test_ds, _ = get_datasets(args.data)
    preds, targets = predict(model, make_loader(test_ds, args.batch_size, shuffle=False), device)
    cm = confusion_matrix(preds, targets, len(classes))
    pca = per_class_accuracy(cm)

    print(f"Test images: {len(targets)}")
    print(f"Test accuracy: {accuracy(preds, targets):.1%}")
    print("\nHardest classes:")
    for i in pca.argsort()[:5].tolist():
        print(f"  {classes[i]:<30} {pca[i]:.1%}")
    off = cm.clone()
    off.fill_diagonal_(0)
    print("\nMost common confusions (true -> predicted):")
    for idx in off.flatten().argsort(descending=True)[:5].tolist():
        t, p = divmod(idx, len(classes))
        if off[t, p] > 0:
            print(f"  {classes[t]} -> {classes[p]}: {off[t, p].item()} images")

    ckpt_path = Path(args.checkpoint)
    hist = ckpt_path.with_name(ckpt_path.stem + "_history.json")
    if hist.exists():
        out = ckpt_path.with_name(ckpt_path.stem + "_curves.png")
        plot_history(hist, out)
        print(f"\nSaved training curves to {out}")


if __name__ == "__main__":
    main()
