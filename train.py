"""Two-stage transfer learning.

Stage 1: freeze the pretrained ResNet, train only the new head (a few epochs).
Stage 2: unfreeze the last stages and fine-tune with a 10x lower learning rate.
The checkpoint with the best validation accuracy is kept (simple early stopping).

    python train.py                                   # Oxford 102 Flowers
    python train.py --data path/to/my_dataset         # your own ImageFolder data
    python train.py --scratch                         # baseline without pretraining
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from classifier.data import get_datasets, make_loader
from classifier.engine import accuracy, predict, train_one_epoch
from classifier.model import build_model, count_trainable, unfreeze


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="flowers102")
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--head-epochs", type=int, default=5)
    ap.add_argument("--finetune-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=4, help="Stop after N epochs without improvement")
    ap.add_argument("--scratch", action="store_true", help="Random init, all layers trained (baseline)")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    train_ds, val_ds, _, classes = get_datasets(args.data)
    train_dl = make_loader(train_ds, args.batch_size, shuffle=True)
    val_dl = make_loader(val_ds, args.batch_size, shuffle=False)

    model = build_model(len(classes), args.backbone, pretrained=not args.scratch,
                        freeze_backbone=not args.scratch).to(device)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    tag = f"{args.backbone}{'_scratch' if args.scratch else ''}"
    history, best_acc, stale = [], 0.0, 0

    stages = [("head", args.head_epochs, args.lr)]
    if not args.scratch:
        stages.append(("finetune", args.finetune_epochs, args.lr / 10))
    else:
        stages = [("scratch", args.head_epochs + args.finetune_epochs, args.lr)]

    for stage, epochs, lr in stages:
        if stage == "finetune":
            unfreeze(model, "layer3")
            stale = 0
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        print(f"\n== {stage}: {count_trainable(model):,} trainable parameters, lr={lr:g}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(model, train_dl, optimizer, device)
            val_acc = accuracy(*predict(model, val_dl, device))
            scheduler.step()
            history.append(dict(stage=stage, epoch=epoch, train_loss=train_loss,
                                train_acc=train_acc, val_acc=val_acc))
            flag = ""
            if val_acc > best_acc:
                best_acc, stale, flag = val_acc, 0, "  * best"
                torch.save({"state_dict": model.state_dict(), "classes": classes,
                            "backbone": args.backbone}, out / f"{tag}.pt")
            else:
                stale += 1
            print(f"{stage} {epoch:2d}/{epochs}  loss {train_loss:.3f}  train {train_acc:.1%}  "
                  f"val {val_acc:.1%}  ({time.time() - t0:.0f}s){flag}")
            if stale >= args.patience:
                print(f"No improvement for {args.patience} epochs - stopping this stage.")
                break

    (out / f"{tag}_history.json").write_text(json.dumps(history, indent=1))
    print(f"\nBest validation accuracy: {best_acc:.1%}  ->  {out / f'{tag}.pt'}")


if __name__ == "__main__":
    main()
