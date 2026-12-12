# Image Classification with Transfer Learning

Fine-tunes an ImageNet-pretrained **ResNet** in PyTorch to classify images from a small dataset. The default dataset is **Oxford 102 Flowers** (102 species, only 10 training images per class), downloaded automatically. Any folder of your own images works too.

## Approach

**Two-stage training**

1. *Head only* – the pretrained ResNet is frozen and only a new classification layer is trained. With 10 images per class, this avoids destroying the pretrained features.
2. *Fine-tuning* – the last two ResNet stages (`layer3`, `layer4`) are unfrozen and trained with a 10× lower learning rate, so they adapt to the new domain without forgetting.

**Against overfitting**

- Training-only augmentation: random resized crops, flips, rotation and colour jitter.
- Dropout before the head, label smoothing, weight decay (AdamW) and a cosine learning-rate schedule.
- Early stopping: the checkpoint with the best *validation* accuracy is kept, and a stage stops after several epochs without improvement.

**Evaluation**

`evaluate.py` reports test accuracy on the held-out test split (6,149 images for Flowers102), the five hardest classes, the most common confusions (true → predicted) and plots the train/validation curves.

**Baseline**

`python train.py --scratch` trains the same network from random weights. Comparing the two shows how much the pretrained features help when data is scarce.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python train.py                    # downloads Flowers102 (~350 MB) and trains
python evaluate.py checkpoints/resnet18.pt
python predict.py checkpoints/resnet18.pt my_flower.jpg --top 3
```

A GPU is recommended (a free Google Colab T4 trains ResNet-18 in a few minutes). On CPU it works but is slow.

**Your own dataset** – arrange images like this and pass the folder with `--data`:

```
my_dataset/
  train/  cats/*.jpg  dogs/*.jpg ...
  val/    cats/*.jpg  dogs/*.jpg ...
  test/   (optional, same layout)
```

```bash
python train.py --data my_dataset --backbone resnet50
```

## Tests

```bash
python -m pytest
```

They run on CPU with tiny random tensors and no downloads: output shapes, which layers are frozen/unfrozen, transform sizes, that a training step lowers the loss, and the confusion-matrix maths.

## Structure

```
classifier/
  data.py      datasets, augmentation, loaders
  model.py     ResNet + new head, freeze / unfreeze
  engine.py    train loop, prediction, confusion matrix
train.py       two-stage training with early stopping
evaluate.py    test accuracy, hardest classes, confusions, curves
predict.py     classify your own images
tests/
```
