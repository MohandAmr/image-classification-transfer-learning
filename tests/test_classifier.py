"""Fast CPU tests on tiny random images (no downloads).  python -m pytest"""

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from classifier.data import eval_transform, train_transform
from classifier.engine import confusion_matrix, per_class_accuracy, predict, train_one_epoch
from classifier.model import build_model, count_trainable, unfreeze


def tiny_model(num_classes=3):
    return build_model(num_classes, "resnet18", pretrained=False, freeze_backbone=True)


def test_head_has_right_output_size():
    out = tiny_model(5)(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 5)


def test_freeze_then_unfreeze():
    model = tiny_model()
    head_only = count_trainable(model)
    assert head_only == 512 * 3 + 3  # only the new Linear layer
    unfreeze(model, "layer3")
    assert count_trainable(model) > head_only
    assert not any(p.requires_grad for p in model.layer1.parameters())
    assert all(p.requires_grad for p in model.layer4.parameters())


def test_transforms_output_shape():
    img = Image.new("RGB", (300, 200), color=(120, 80, 40))
    assert train_transform(128)(img).shape == (3, 128, 128)
    assert eval_transform(128)(img).shape == (3, 128, 128)


def test_training_step_reduces_loss_on_tiny_batch():
    torch.manual_seed(0)
    x, y = torch.randn(8, 3, 64, 64), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    model = tiny_model()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    first, _ = train_one_epoch(model, loader, opt, "cpu")
    for _ in range(15):
        last, _ = train_one_epoch(model, loader, opt, "cpu")
    assert last < first


def test_predict_and_confusion_matrix():
    loader = DataLoader(TensorDataset(torch.randn(6, 3, 64, 64), torch.tensor([0, 1, 2, 0, 1, 2])), batch_size=3)
    preds, targets = predict(tiny_model(), loader, "cpu")
    assert preds.shape == targets.shape == (6,)
    cm = confusion_matrix(torch.tensor([0, 1, 1, 2]), torch.tensor([0, 1, 2, 2]), 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    assert per_class_accuracy(cm).tolist() == [1.0, 1.0, 0.5]
