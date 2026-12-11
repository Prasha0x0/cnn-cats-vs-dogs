"""
Cats vs dogs image classification: a CNN built from scratch vs ResNet18 transfer learning,
with Grad-CAM to show where the model looks.

Dataset: Microsoft Cats and Dogs (Kaggle "PetImages"), folders PetImages/Cat and PetImages/Dog
Run:     python cnn_cats_dogs.py --data data/PetImages
         python cnn_cats_dogs.py --data data/PetImages --max-per-class 2000   (faster, on a CPU)
Out:     outputs/  (figures, metrics.json, best model weights)

Each "# %%" marks a cell, so the file also runs cell by cell in VS Code or Jupyter.
"""
# %% Imports and settings
import argparse
import json
import random
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/PetImages", help="folder with one sub-folder per class")
parser.add_argument("--out", default="outputs")
parser.add_argument("--max-per-class", type=int, default=0, help="0 = use every image")
parser.add_argument("--img-size", type=int, default=128)
parser.add_argument("--epochs-cnn", type=int, default=15)
parser.add_argument("--epochs-resnet", type=int, default=4)
parser.add_argument("--batch-size", type=int, default=64)
args, _ = parser.parse_known_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")  # some JPEGs have broken EXIF data

# %% 1. Find the images and drop broken files
# PetImages contains a few corrupt or empty files; opening every image once finds them.
root = Path(args.data)
CLASSES = sorted(p.name for p in root.iterdir() if p.is_dir())  # ['Cat', 'Dog']
print("Classes:", CLASSES)

SIDE = int(args.img_size * 1.15)  # store slightly larger than the model input, for random crops

def load_image(path):
    """Open, convert to RGB and resize. Returns None if the file is broken."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((SIDE * 2, SIDE * 2))
            return im.resize((SIDE, SIDE))
    except Exception:
        return None

samples, broken = [], 0
for label, cls in enumerate(CLASSES):
    files = sorted(p for p in (root / cls).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.shuffle(files)
    if args.max_per_class:
        files = files[: args.max_per_class]
    for f in files:
        img = load_image(f)
        if img is None:
            broken += 1
            continue
        # keep every image in memory as a uint8 tensor: decoding once makes training much faster
        samples.append((torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1), label, f.name))
print(f"Loaded {len(samples)} images, skipped {broken} broken files")

# %% 2. Train / validation / test split (70 / 15 / 15)
random.shuffle(samples)
n = len(samples)
n_train, n_val = int(0.70 * n), int(0.15 * n)
train_s, val_s, test_s = samples[:n_train], samples[n_train:n_train + n_val], samples[n_train + n_val:]
print(f"Train {len(train_s)}, validation {len(val_s)}, test {len(test_s)}")

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics (ResNet18 expects them)
train_tf = v2.Compose([
    v2.RandomResizedCrop(args.img_size, scale=(0.7, 1.0)),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(10),
    v2.ColorJitter(0.2, 0.2, 0.2),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
eval_tf = v2.Compose([
    v2.CenterCrop(args.img_size),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])

class Images(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, label, _ = self.items[i]
        return self.transform(img), label

loaders = {
    "train": DataLoader(Images(train_s, train_tf), batch_size=args.batch_size, shuffle=True),
    "val": DataLoader(Images(val_s, eval_tf), batch_size=args.batch_size),
    "test": DataLoader(Images(test_s, eval_tf), batch_size=args.batch_size),
}

def denormalize(x):
    return (x * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)).clamp(0, 1)

xb, yb = next(iter(loaders["train"]))
fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
for ax, img, lab in zip(axes.flat, xb, yb):
    ax.imshow(denormalize(img).permute(1, 2, 0))
    ax.set_title(CLASSES[lab])
    ax.axis("off")
plt.suptitle("Training images after augmentation")
plt.tight_layout()
plt.savefig(OUT / "augmented_samples.png", dpi=120)
plt.close()

# %% 3. Model 1: a CNN from scratch
class SimpleCNN(nn.Module):
    """4 blocks of Conv -> BatchNorm -> ReLU -> MaxPool, then a small classifier."""
    def __init__(self, n_classes=2):
        super().__init__()
        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

def run_epoch(model, loader, optimizer=None):
    """One pass over the data. Trains when an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = F.cross_entropy(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count

def fit(model, epochs, optimizer, scheduler, name):
    model.to(device)
    history, best_acc = [], 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"])
        scheduler.step()
        history.append((tr_loss, tr_acc, va_loss, va_acc))
        if va_acc > best_acc:  # keep the best epoch, measured on validation data
            best_acc = va_acc
            torch.save(model.state_dict(), OUT / f"{name}.pt")
        print(f"[{name}] epoch {epoch:2d}/{epochs}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(torch.load(OUT / f"{name}.pt", map_location=device))
    return np.array(history)

cnn = SimpleCNN(len(CLASSES))
print(f"\nSimpleCNN parameters: {sum(p.numel() for p in cnn.parameters()):,}")
opt = torch.optim.AdamW(cnn.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_cnn)
hist_cnn = fit(cnn, args.epochs_cnn, opt, sched, "simple_cnn")

# %% 4. Model 2: transfer learning with ResNet18 pretrained on ImageNet
resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
resnet.fc = nn.Linear(resnet.fc.in_features, len(CLASSES))  # new head for 2 classes
print(f"ResNet18 parameters: {sum(p.numel() for p in resnet.parameters()):,}")
# Small learning rate for the pretrained layers, larger for the new head
opt = torch.optim.AdamW([
    {"params": [p for n, p in resnet.named_parameters() if not n.startswith("fc.")], "lr": 1e-4},
    {"params": resnet.fc.parameters(), "lr": 1e-3},
], weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_resnet)
hist_res = fit(resnet, args.epochs_resnet, opt, sched, "resnet18")

# %% 5. Evaluate both models on the test set
@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(F.softmax(model(x.to(device)), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs), torch.cat(labels)

results = {}
for name, model in [("SimpleCNN (from scratch)", cnn), ("ResNet18 (transfer learning)", resnet)]:
    probs, labels = predict(model, loaders["test"])
    preds = probs.argmax(1)
    acc = (preds == labels).float().mean().item()
    results[name] = {"test_accuracy": round(acc, 4), "probs": probs, "preds": preds, "labels": labels}
    print(f"\n{name}: test accuracy {acc:.4f}")
    print(classification_report(labels, preds, target_names=CLASSES, digits=3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for hist, name, color in [(hist_cnn, "SimpleCNN", "#5b8db8"), (hist_res, "ResNet18", "#c27c4e")]:
    ep = range(1, len(hist) + 1)
    axes[0].plot(ep, hist[:, 0], color=color, ls="--", label=f"{name} train")
    axes[0].plot(ep, hist[:, 2], color=color, label=f"{name} val")
    axes[1].plot(ep, hist[:, 1], color=color, ls="--", label=f"{name} train")
    axes[1].plot(ep, hist[:, 3], color=color, label=f"{name} val")
axes[0].set_title("Loss")
axes[1].set_title("Accuracy")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "training_curves.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, r) in zip(axes, results.items()):
    ConfusionMatrixDisplay.from_predictions(r["labels"], r["preds"], display_labels=CLASSES,
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{name}\naccuracy {r['test_accuracy']:.3f}", fontsize=10)
plt.tight_layout()
plt.savefig(OUT / "confusion_matrices.png", dpi=150)
plt.close()

# %% 6. Mistakes: the test images the best model got most wrong
best_name = max(results, key=lambda k: results[k]["test_accuracy"])
best_model = resnet if "ResNet" in best_name else cnn
r = results[best_name]
wrong = (r["preds"] != r["labels"]).nonzero().flatten()
wrong = wrong[torch.argsort(r["probs"][wrong].max(1).values, descending=True)][:8]
if len(wrong):
    fig, axes = plt.subplots(1, len(wrong), figsize=(2.3 * len(wrong), 3))
    for ax, i in zip(np.atleast_1d(axes), wrong):
        img, label, _ = test_s[i]
        ax.imshow(img.permute(1, 2, 0))
        ax.set_title(f"true {CLASSES[label]}\npred {CLASSES[r['preds'][i]]} {r['probs'][i].max():.0%}", fontsize=9)
        ax.axis("off")
    plt.suptitle(f"Most confident mistakes ({best_name})")
    plt.tight_layout()
    plt.savefig(OUT / "mistakes.png", dpi=130)
    plt.close()

# %% 7. Grad-CAM: which part of the image drove the decision?
def grad_cam(model, layer, x, target):
    """Weight the last conv layer's feature maps by the gradient of the target class score."""
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    model.eval()
    model.zero_grad()
    out = model(x.unsqueeze(0).to(device))
    out[0, target].backward()
    h1.remove()
    h2.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()

layer = resnet.layer4 if best_model is resnet else cnn.features[-1]
fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
for col, i in enumerate(range(6)):
    img, label, _ = test_s[i]
    x = eval_tf(img)
    pred = int(r["preds"][i])
    cam = grad_cam(best_model, layer, x, pred)
    shown = denormalize(x).permute(1, 2, 0).numpy()
    axes[0, col].imshow(shown)
    axes[0, col].set_title(f"true {CLASSES[label]}", fontsize=9)
    axes[1, col].imshow(shown)
    axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
    axes[1, col].set_title(f"pred {CLASSES[pred]} {r['probs'][i].max():.0%}", fontsize=9)
    axes[0, col].axis("off")
    axes[1, col].axis("off")
plt.suptitle(f"Grad-CAM: where {best_name} looks")
plt.tight_layout()
plt.savefig(OUT / "grad_cam.png", dpi=130)
plt.close()

# %% 8. Save metrics
metrics = {
    "images_used": len(samples), "broken_files_skipped": broken,
    "split": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
    "img_size": args.img_size,
    "models": {name: {"test_accuracy": r["test_accuracy"]} for name, r in results.items()},
    "best_model": best_name,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"\nSaved figures, metrics and weights to {OUT}/")
