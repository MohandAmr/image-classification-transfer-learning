"""Classify one or more images with a trained checkpoint.

    python predict.py checkpoints/resnet18.pt photo1.jpg photo2.jpg --top 3
"""

import argparse

import torch
from PIL import Image

from classifier.data import eval_transform
from classifier.model import build_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    classes = ckpt["classes"]
    model = build_model(len(classes), ckpt["backbone"], pretrained=False, freeze_backbone=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = eval_transform()

    for path in args.images:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = model(x).softmax(1)[0]
        top = probs.topk(min(args.top, len(classes)))
        print(path)
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {classes[i]:<30} {p:.1%}")


if __name__ == "__main__":
    main()
