"""
Phase 3 Experiment Runner for Military Aircraft Classification (114 classes).
Tuned for: Intel i7 10th Gen (8C/16T) + NVIDIA GeForce RTX 2070 Super (8 GB VRAM, SM 7.5).
Reads directly from dataset/crop/<class> without modifying or duplicating the dataset on disk.

Usage examples:
  python train_phase3.py --list
  python train_phase3.py --audit
  python train_phase3.py --exp exp2
  python train_phase3.py --exp exp2 exp3
  python train_phase3.py --exp exp4 --workers 6
  python train_phase3.py --eval runs/exp3_aug_labelsmooth/best_model.pth
  python train_phase3.py --eval runs/exp4_res300/best_model.pth runs/exp5_convnext_small/best_model.pth
"""

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

DEFAULT_DATA_DIR = "dataset/crop"
DEFAULT_RUNS_DIR = "runs"
CLASSES_JSON = "classes.json"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_and_amp_dtype(use_amp: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not use_amp or device.type != "cuda":
        return device, None
    # RTX 2070 Super is Turing (SM 7.5) -> FP16 Tensor Cores (bf16 only on Ampere SM >= 8.0)
    major, _ = torch.cuda.get_device_capability(device)
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    return device, amp_dtype


def prepare_data(data_dir: str) -> pd.DataFrame:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: '{data_dir}'")
    filepaths, labels = [], []
    for fold in sorted(os.listdir(data_dir)):
        foldpath = os.path.join(data_dir, fold)
        if os.path.isdir(foldpath):
            for fname in sorted(os.listdir(foldpath)):
                if fname.lower().endswith(IMAGE_EXTS):
                    filepaths.append(os.path.join(foldpath, fname))
                    labels.append(fold)
    if not filepaths:
        raise RuntimeError(f"No images found under '{data_dir}'")
    return pd.DataFrame({"filepaths": filepaths, "labels": labels})


def make_splits(data_dir: str, seed: int = 42):
    """Exact same 70/15/15 stratified split as Phase 2 for apples-to-apples comparison."""
    df = prepare_data(data_dir)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df["labels"], random_state=seed
    )
    test_df, valid_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["labels"], random_state=seed
    )
    unique_labels = sorted(train_df["labels"].unique())
    class_to_idx = {label: i for i, label in enumerate(unique_labels)}

    with open(CLASSES_JSON, "w", encoding="utf-8") as f:
        json.dump(unique_labels, f, indent=2)

    return train_df, valid_df, test_df, unique_labels, class_to_idx


def run_data_audit(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    print(f"Dataset splits -> Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")
    counts = train_df["labels"].value_counts()
    print(f"Classes: {len(counts)} | Max class: {counts.index[0]} ({counts.iloc[0]}) | "
          f"Min class: {counts.index[-1]} ({counts.iloc[-1]}) | "
          f"Imbalance ratio: {counts.max() / counts.min():.1f}x")
    print("\nTop 10 largest classes:")
    print(counts.head(10).to_string())
    print("\nBottom 10 smallest classes:")
    print(counts.tail(10).to_string())

    sample_paths = train_df["filepaths"].sample(min(2000, len(train_df)), random_state=42)
    widths, heights, ratios = [], [], []
    for p in sample_paths:
        with Image.open(p) as im:
            w, h = im.size
            widths.append(w)
            heights.append(h)
            ratios.append(w / max(h, 1))
    print(f"\nCrop dimensions (sample of {len(widths)}):")
    print(f"  Width  -> min={min(widths)}, median={int(np.median(widths))}, p95={int(np.percentile(widths, 95))}, max={max(widths)}")
    print(f"  Height -> min={min(heights)}, median={int(np.median(heights))}, p95={int(np.percentile(heights, 95))}, max={max(heights)}")
    print(f"  Aspect ratio (W/H) -> p05={np.percentile(ratios, 5):.2f}, median={np.median(ratios):.2f}, p95={np.percentile(ratios, 95):.2f}")


class PadToSquare:
    """Optional letterbox padding (kept configurable; disabled by default after Exp 1 findings)."""
    def __init__(self, fill=(124, 116, 104)):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_top = (max_side - h) // 2
        return ImageOps.expand(
            img,
            (pad_left, pad_top, max_side - w - pad_left, max_side - h - pad_top),
            fill=self.fill,
        )


class AircraftDataset(Dataset):
    """Fast dataset using plain Python lists and libjpeg DCT draft scaling (zero disk writes)."""
    def __init__(self, dataframe: pd.DataFrame, class_to_idx: dict, transform=None, draft_size=None):
        self.filepaths = dataframe["filepaths"].tolist()
        self.labels = [class_to_idx[lbl] for lbl in dataframe["labels"].tolist()]
        self.transform = transform
        self.draft_size = draft_size

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        img_path = self.filepaths[idx]
        label = self.labels[idx]

        with Image.open(img_path) as im:
            # Speed up large JPEG decoding in-memory without touching files on disk
            if self.draft_size is not None and im.format == "JPEG":
                im.draft("RGB", self.draft_size)
            image = im.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def build_transforms(img_size, mean, std, pad_to_square=False, normalize=True, augment=False):
    train_ops = []
    eval_ops = []

    if pad_to_square:
        train_ops.append(PadToSquare())
        eval_ops.append(PadToSquare())

    train_ops.append(transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BILINEAR))
    eval_ops.append(transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BILINEAR))

    if augment:
        train_ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, fill=(124, 116, 104)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ])

    train_ops.append(transforms.ToTensor())
    eval_ops.append(transforms.ToTensor())

    if normalize:
        train_ops.append(transforms.Normalize(mean=mean, std=std))
        eval_ops.append(transforms.Normalize(mean=mean, std=std))

    if augment:
        train_ops.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)))

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


class AircraftClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        architecture: str = "efficientnet_b3",
        pretrained: bool = True,
        global_pool: str = "avg",
        dense_units: int = 256,
        dropout_rate: float = 0.3,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        create_kwargs = {
            "pretrained": pretrained,
            "num_classes": 0,
            "global_pool": global_pool,
        }
        if drop_path_rate > 0.0:
            create_kwargs["drop_path_rate"] = drop_path_rate

        self.base_model = timm.create_model(architecture, **create_kwargs)
        num_features = self.base_model.num_features

        if dense_units and dense_units > 0:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(num_features, dense_units),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(dense_units, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout_rate),
                nn.Linear(num_features, num_classes),
            )

    def forward(self, x):
        return self.classifier(self.base_model(x))


def compute_class_weights(train_df: pd.DataFrame, class_to_idx: dict) -> torch.Tensor:
    counts = train_df["labels"].value_counts()
    total = len(train_df)
    num_classes = len(class_to_idx)
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for label, idx in class_to_idx.items():
        w = math.sqrt(total / (num_classes * counts[label]))
        weights[idx] = min(w, 5.0)
    return weights


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Run validation in pure FP32 to guarantee numerical stability (no FP16 NaN overflow)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top5_correct = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(labels.cpu().numpy())

            k = min(5, outputs.size(1))
            top5 = outputs.topk(k, dim=1).indices
            top5_correct += top5.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    avg_loss = total_loss / total_samples
    acc = float((all_preds == all_targets).mean())
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    top5_acc = top5_correct / total_samples
    return avg_loss, acc, macro_f1, top5_acc, all_preds, all_targets


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool) -> DataLoader:
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def run_experiment(
    cfg: dict,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    unique_labels: list,
    class_to_idx: dict,
    runs_root: str = DEFAULT_RUNS_DIR,
):
    set_seed(cfg.get("seed", 42))
    device, amp_dtype = get_device_and_amp_dtype(cfg.get("use_amp", True))
    use_amp = amp_dtype is not None

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    exp_dir = os.path.join(runs_root, cfg["name"])
    os.makedirs(exp_dir, exist_ok=True)
    log_path = os.path.join(exp_dir, "train_log.txt")
    ckpt_path = os.path.join(exp_dir, "best_model.pth")
    writer = SummaryWriter(log_dir=os.path.join(exp_dir, "tb"))

    model = AircraftClassifier(
        num_classes=len(unique_labels),
        architecture=cfg["architecture"],
        pretrained=True,
        global_pool=cfg["global_pool"],
        dense_units=cfg["dense_units"],
        dropout_rate=cfg["dropout_rate"],
        drop_path_rate=cfg.get("drop_path_rate", 0.0),
    ).to(device)

    data_cfg = timm.data.resolve_model_data_config(model.base_model)
    mean = tuple(data_cfg["mean"])
    std = tuple(data_cfg["std"])
    img_size = tuple(cfg["img_size"])
    # Safe 2x draft decode target for JPEGs: accelerates huge photos without hurting quality
    draft_size = (img_size[0] * 2, img_size[1] * 2)

    train_tf, eval_tf = build_transforms(
        img_size=img_size,
        mean=mean,
        std=std,
        pad_to_square=cfg["pad_to_square"],
        normalize=cfg["normalize"],
        augment=cfg["augment"],
    )
    train_ds = AircraftDataset(train_df, class_to_idx, transform=train_tf, draft_size=draft_size)
    valid_ds = AircraftDataset(valid_df, class_to_idx, transform=eval_tf, draft_size=draft_size)

    num_workers = cfg.get("num_workers", 6)
    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, cfg["batch_size"], shuffle=True, num_workers=num_workers, pin_memory=pin)
    valid_loader = make_loader(valid_ds, cfg["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=pin)

    class_weights = (
        compute_class_weights(train_df, class_to_idx).to(device)
        if cfg.get("use_class_weights", False)
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.get("label_smoothing", 0.0),
    )

    opt_name = cfg["optimizer"].lower()
    if opt_name == "adamax":
        optimizer = torch.optim.Adamax(model.parameters(), lr=cfg["head_lr"], weight_decay=cfg["weight_decay"])
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["head_lr"], weight_decay=cfg["weight_decay"])
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            [
                {"params": model.base_model.parameters(), "lr": cfg["backbone_lr"]},
                {"params": model.classifier.parameters(), "lr": cfg["head_lr"]},
            ],
            weight_decay=cfg["weight_decay"],
        )
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(
            [
                {"params": model.base_model.parameters(), "lr": cfg["backbone_lr"]},
                {"params": model.classifier.parameters(), "lr": cfg["head_lr"]},
            ],
            momentum=0.9,
            weight_decay=cfg["weight_decay"],
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)

    sched_name = cfg.get("scheduler", "none").lower()
    scheduler = None
    step_per_update = False
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=1e-6
        )
    elif sched_name == "onecycle":
        max_lrs = [pg["lr"] for pg in optimizer.param_groups]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lrs, epochs=cfg["epochs"], steps_per_epoch=updates_per_epoch
        )
        step_per_update = True

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_score = -1.0
    best_metrics = {}
    no_improve = 0
    patience = cfg.get("early_stopping_patience", 5)
    freeze_epochs = cfg.get("freeze_backbone_epochs", 0)
    start_time = time.time()

    with open(log_path, "w", encoding="utf-8") as log_file:
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        header = (
            f"=== Experiment: {cfg['name']} ({datetime.now().isoformat(timespec='seconds')}) ===\n"
            f"Hardware: {gpu_name} | amp_dtype={amp_dtype} | workers={num_workers} | "
            f"effective_bs={cfg['batch_size'] * grad_accum_steps}\n"
            f"Config: {json.dumps(cfg)}\n"
        )
        print(header)
        log_file.write(header + "\n")

        for epoch in range(cfg["epochs"]):
            ep_start = time.time()

            # Keep BatchNorm frozen whenever backbone parameters are frozen
            if epoch < freeze_epochs:
                for p in model.base_model.parameters():
                    p.requires_grad = False
                model.train()
                model.base_model.eval()
            else:
                for p in model.base_model.parameters():
                    p.requires_grad = True
                model.train()

            running_loss, correct, total = 0.0, 0, 0
            data_wait_sec = 0.0
            optimizer.zero_grad(set_to_none=True)

            t_batch = time.time()
            for step, (images, labels) in enumerate(train_loader, start=1):
                data_wait_sec += time.time() - t_batch

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    scaled_loss = loss / grad_accum_steps

                scaler.scale(scaled_loss).backward()

                if step % grad_accum_steps == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None and step_per_update:
                        scheduler.step()

                bs = labels.size(0)
                running_loss += loss.item() * bs
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += bs
                t_batch = time.time()

            if scheduler is not None and not step_per_update:
                scheduler.step()

            train_loss = running_loss / total
            train_acc = correct / total
            val_loss, val_acc, val_f1, val_top5, _, _ = evaluate(model, valid_loader, criterion, device)
            ep_sec = time.time() - ep_start
            imgs_per_sec = (len(train_ds) + len(valid_ds)) / max(ep_sec, 1e-6)

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Acc/train", train_acc, epoch)
            writer.add_scalar("Acc/val", val_acc, epoch)
            writer.add_scalar("MacroF1/val", val_f1, epoch)
            writer.add_scalar("Top5/val", val_top5, epoch)
            writer.add_scalar("LR/backbone", optimizer.param_groups[0]["lr"], epoch)
            writer.add_scalar("LR/head", optimizer.param_groups[-1]["lr"], epoch)

            line = (
                f"Epoch {epoch+1:02d}/{cfg['epochs']:02d} "
                f"({ep_sec:.1f}s | data_wait={data_wait_sec:.1f}s | {imgs_per_sec:.0f} img/s) | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_top5={val_top5:.4f}"
            )
            print(line)
            log_file.write(line + "\n")
            log_file.flush()

            if val_f1 > best_score:
                best_score = val_f1
                no_improve = 0
                best_metrics = {
                    "best_epoch": epoch + 1,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "val_top5": val_top5,
                }
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "config": {
                            **cfg,
                            "img_size": list(img_size),
                            "mean": list(mean),
                            "std": list(std),
                            "num_classes": len(unique_labels),
                        },
                        "metrics": best_metrics,
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1
                if no_improve >= patience:
                    stop_msg = f"Early stopping triggered at epoch {epoch+1}."
                    print(stop_msg)
                    log_file.write(stop_msg + "\n")
                    break

    total_min = (time.time() - start_time) / 60.0
    hparam_dict = {
        k: (str(v) if isinstance(v, (tuple, list)) else v)
        for k, v in cfg.items()
        if isinstance(v, (int, float, str, bool, tuple, list))
    }
    writer.add_hparams(
        hparam_dict,
        {
            "hparam/val_acc": best_metrics["val_acc"],
            "hparam/val_macro_f1": best_metrics["val_macro_f1"],
            "hparam/val_top5": best_metrics["val_top5"],
            "hparam/val_loss": best_metrics["val_loss"],
        },
    )
    writer.close()

    summary_csv = os.path.join(runs_root, "experiments_summary.csv")
    row = {
        "name": cfg["name"],
        "architecture": cfg["architecture"],
        "img_size": str(list(img_size)),
        "effective_bs": cfg["batch_size"] * grad_accum_steps,
        "optimizer": cfg["optimizer"],
        "scheduler": cfg["scheduler"],
        "pad_to_square": cfg["pad_to_square"],
        "normalize": cfg["normalize"],
        "augment": cfg["augment"],
        "label_smoothing": cfg["label_smoothing"],
        "use_class_weights": cfg.get("use_class_weights", False),
        "val_acc": round(best_metrics["val_acc"], 4),
        "val_macro_f1": round(best_metrics["val_macro_f1"], 4),
        "val_top5": round(best_metrics["val_top5"], 4),
        "val_loss": round(best_metrics["val_loss"], 4),
        "best_epoch": best_metrics["best_epoch"],
        "train_minutes": round(total_min, 2),
    }
    file_exists = os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            w.writeheader()
        w.writerow(row)

    print(f"Finished {cfg['name']} in {total_min:.1f} min | Best: {best_metrics}\n")
    return ckpt_path, best_metrics


def predict_probs_for_ckpt(ckpt_path: str, dataframe: pd.DataFrame, class_to_idx: dict, num_workers: int = 6):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    img_size = tuple(cfg["img_size"])

    model = AircraftClassifier(
        num_classes=cfg["num_classes"],
        architecture=cfg["architecture"],
        pretrained=False,
        global_pool=cfg["global_pool"],
        dense_units=cfg["dense_units"],
        dropout_rate=cfg["dropout_rate"],
        drop_path_rate=cfg.get("drop_path_rate", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, eval_tf = build_transforms(
        img_size=img_size,
        mean=tuple(cfg["mean"]),
        std=tuple(cfg["std"]),
        pad_to_square=cfg["pad_to_square"],
        normalize=cfg["normalize"],
        augment=False,
    )
    ds = AircraftDataset(
        dataframe, class_to_idx, transform=eval_tf, draft_size=(img_size[0] * 2, img_size[1] * 2)
    )
    loader = make_loader(ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    all_probs, all_targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_targets.append(labels.numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_targets, axis=0)


def evaluate_on_test(
    ckpt_paths: list,
    test_df: pd.DataFrame,
    unique_labels: list,
    class_to_idx: dict,
    out_dir: str = os.path.join(DEFAULT_RUNS_DIR, "test_eval"),
    num_workers: int = 6,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    probs_list = []
    targets = None
    for path in ckpt_paths:
        print(f"Running test inference with: {path}")
        probs, targets = predict_probs_for_ckpt(path, test_df, class_to_idx, num_workers=num_workers)
        acc_single = float((probs.argmax(axis=1) == targets).mean())
        f1_single = float(f1_score(targets, probs.argmax(axis=1), average="macro", zero_division=0))
        print(f"  -> Single model TEST Acc={acc_single:.4f} | Macro F1={f1_single:.4f}")
        probs_list.append(probs)

    ensemble_probs = np.mean(probs_list, axis=0)
    preds = ensemble_probs.argmax(axis=1)
    test_acc = float((preds == targets).mean())
    test_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    test_top5 = float(np.any(np.argsort(-ensemble_probs, axis=1)[:, :5] == targets[:, None], axis=1).mean())

    summary = (
        f"Checkpoints: {ckpt_paths}\n"
        f"TEST Accuracy:  {test_acc:.4f}\n"
        f"TEST Top-5 Acc: {test_top5:.4f}\n"
        f"TEST Macro F1:  {test_f1:.4f}\n"
    )
    print("\n=== FINAL TEST RESULTS ===")
    print(summary)

    report = classification_report(targets, preds, target_names=unique_labels, digits=4, zero_division=0)
    with open(os.path.join(out_dir, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n" + report)

    cm = confusion_matrix(targets, preds)
    np.fill_diagonal(cm, 0)
    flat_indices = np.argsort(cm.ravel())[::-1][:15]
    conf_lines = ["Top 15 Most Confused Pairs (True -> Predicted : Count):"]
    for idx in flat_indices:
        r, c = divmod(idx, len(unique_labels))
        if cm[r, c] > 0:
            conf_lines.append(f"  {unique_labels[r]:14s} -> {unique_labels[c]:14s} : {cm[r, c]}")
    conf_text = "\n".join(conf_lines)
    print(conf_text)
    with open(os.path.join(out_dir, "top_confusions.txt"), "w", encoding="utf-8") as f:
        f.write(conf_text + "\n")

    # Save a 4x4 visual grid of high-confidence misclassifications for presentation slides
    wrong_idxs = np.where(preds != targets)[0]
    if len(wrong_idxs) > 0:
        wrong_confs = ensemble_probs[wrong_idxs, preds[wrong_idxs]]
        top_wrong = wrong_idxs[np.argsort(-wrong_confs)[:16]]
        test_paths = test_df["filepaths"].tolist()

        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        for ax, sample_idx in zip(axes.flat, top_wrong):
            with Image.open(test_paths[sample_idx]) as im:
                ax.imshow(im.convert("RGB"))
            true_name = unique_labels[targets[sample_idx]]
            pred_name = unique_labels[preds[sample_idx]]
            conf = ensemble_probs[sample_idx, preds[sample_idx]] * 100.0
            ax.set_title(f"T: {true_name}\nP: {pred_name} ({conf:.0f}%)", fontsize=9)
            ax.axis("off")
        for ax in axes.flat[len(top_wrong):]:
            ax.axis("off")
        plt.tight_layout()
        grid_path = os.path.join(out_dir, "misclassified_examples.png")
        plt.savefig(grid_path, dpi=150)
        plt.close(fig)
        print(f"Saved report and error grid to '{out_dir}'")


def build_presets(num_workers: int = 6) -> dict:
    base = {
        "name": "exp0_phase2_baseline",
        "architecture": "efficientnet_b3",
        "global_pool": "max",
        "dense_units": 256,
        "dropout_rate": 0.3,
        "drop_path_rate": 0.0,
        "img_size": (224, 224),
        "batch_size": 16,
        "grad_accum_steps": 1,
        "epochs": 20,
        "optimizer": "adamax",
        "backbone_lr": 1e-3,
        "head_lr": 1e-3,
        "weight_decay": 0.0,
        "scheduler": "none",
        "pad_to_square": False,
        "normalize": False,
        "augment": False,
        "label_smoothing": 0.0,
        "use_class_weights": False,
        "freeze_backbone_epochs": 0,
        "use_amp": False,
        "early_stopping_patience": 5,
        "num_workers": num_workers,
        "seed": 42,
    }

    # Exp 2: Clean AdamW + Cosine + ImageNet norm + avg pool (NO letterbox, safe FP16 AMP)
    exp2 = {
        **base,
        "name": "exp2_adamw_cosine_norm",
        "global_pool": "avg",
        "batch_size": 32,
        "optimizer": "adamw",
        "backbone_lr": 2e-4,
        "head_lr": 1e-3,
        "weight_decay": 1e-2,
        "scheduler": "cosine",
        "pad_to_square": False,
        "normalize": True,
        "freeze_backbone_epochs": 1,
        "use_amp": True,
    }

    # Exp 3: Attack the 13.8% overfitting gap (Data Augmentation + Label Smoothing + DropPath)
    exp3 = {
        **exp2,
        "name": "exp3_aug_labelsmooth",
        "augment": True,
        "label_smoothing": 0.1,
        "drop_path_rate": 0.2,
        "epochs": 25,
    }

    # Exp 4: Native EfficientNet-B3 resolution (300x300), bs=16 x accum=2 -> safe on 8 GB VRAM
    exp4 = {
        **exp3,
        "name": "exp4_res300",
        "img_size": (300, 300),
        "batch_size": 16,
        "grad_accum_steps": 2,
    }

    # Exp 4b: Same as Exp 3 + clipped class weights for rare aircraft classes
    exp4b = {
        **exp3,
        "name": "exp4b_class_weights",
        "use_class_weights": True,
    }

    # Exp 5: Distinct stronger backbone (ConvNeXt-Small pretrained on ImageNet-22k), 8 GB VRAM safe
    exp5 = {
        **exp3,
        "name": "exp5_convnext_small",
        "architecture": "convnext_small.fb_in22k_ft_in1k",
        "img_size": (224, 224),
        "dense_units": 0,
        "dropout_rate": 0.2,
        "drop_path_rate": 0.2,
        "batch_size": 16,
        "grad_accum_steps": 2,
        "backbone_lr": 5e-5,
        "head_lr": 5e-4,
        "epochs": 20,
    }

    return {
        "exp0": base,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
        "exp4b": exp4b,
        "exp5": exp5,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Aircraft Classification Experiment Runner")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Path to dataset/crop")
    parser.add_argument("--runs-dir", type=str, default=DEFAULT_RUNS_DIR, help="Output directory for logs/checkpoints")
    parser.add_argument("--workers", type=int, default=6, help="DataLoader workers (6 recommended for 8C/16T CPU)")
    parser.add_argument("--list", action="store_true", help="List available experiment presets")
    parser.add_argument("--audit", action="store_true", help="Run class imbalance and crop size audit")
    parser.add_argument(
        "--exp",
        nargs="+",
        type=str,
        default=None,
        help="Experiment preset name(s) to run (e.g., exp2, exp3, exp4, exp4b, exp5, or 'suite')",
    )
    parser.add_argument(
        "--eval",
        nargs="+",
        type=str,
        default=None,
        help="Evaluate one or more checkpoints (averaged as ensemble) on the held-out test split",
    )
    args = parser.parse_args()

    presets = build_presets(num_workers=args.workers)

    if args.list:
        print("Available experiment presets:")
        for key, cfg in presets.items():
            eff_bs = cfg["batch_size"] * cfg["grad_accum_steps"]
            print(f"  {key:6s} -> {cfg['name']:24s} | {cfg['architecture']} | {cfg['img_size']} | "
                  f"opt={cfg['optimizer']} | eff_bs={eff_bs} | aug={cfg['augment']}")
        print("  suite  -> runs exp2, exp3, exp4, exp5 sequentially")
        return

    train_df, valid_df, test_df, unique_labels, class_to_idx = make_splits(args.data_dir, seed=42)

    if args.audit:
        run_data_audit(train_df, valid_df, test_df)

    if args.exp:
        keys = ["exp2", "exp3", "exp4", "exp5"] if "suite" in args.exp else args.exp
        for k in keys:
            if k not in presets:
                raise ValueError(f"Unknown preset '{k}'. Run with --list to see valid options.")
            run_experiment(presets[k], train_df, valid_df, unique_labels, class_to_idx, runs_root=args.runs_dir)

    if args.eval:
        evaluate_on_test(args.eval, test_df, unique_labels, class_to_idx, num_workers=args.workers)

    if not (args.audit or args.exp or args.eval):
        parser.print_help()


if __name__ == "__main__":
    main()
