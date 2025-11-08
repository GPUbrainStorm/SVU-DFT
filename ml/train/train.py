from __future__ import annotations

# import necessary libraries for training
import argparse, csv, json, os, platform, random, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

# set random seed for reproducible results
def set_seed(seed: int = 42, deterministic: bool = False):
    import torch.backends.cudnn as cudnn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = deterministic
    cudnn.benchmark = not deterministic

# calculate confusion matrix counts (true positives, false positives, etc)
def confusion_counts(pred: np.ndarray, y: np.ndarray) -> Tuple[int,int,int,int]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn

# safe division that handles divide by zero
def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0

# calculate Matthews correlation coefficient
def mcc(tp, fp, tn, fn) -> float:
    num = (tp * tn) - (fp * fn)
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return float(num) / (den ** 0.5) if den else 0.0

# calculate ROC AUC and PR AUC scores
def roc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float,float]:
    """
    Returns (roc_auc, pr_auc). Uses sklearn if available, else a simple fallback.
    """
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        roc = float(roc_auc_score(y_true, y_score))
        pr = float(average_precision_score(y_true, y_score))
        return roc, pr
    except Exception:
        # fallback: manual calculation if sklearn not available
        thr = np.unique(y_score)
        tpr_list, fpr_list = [], []
        P = (y_true == 1).sum()
        N = (y_true == 0).sum()
        for t in thr:
            pred = (y_score >= t).astype(int)
            tp, fp, tn, fn = confusion_counts(pred, y_true)
            tpr = safe_div(tp, tp + fn)
            fpr = safe_div(fp, fp + tn)
            tpr_list.append(tpr); fpr_list.append(fpr)
        # calculate ROC area under curve
        roc = 0.0
        order = np.argsort(fpr_list)
        xs = np.array(fpr_list)[order]; ys = np.array(tpr_list)[order]
        for i in range(1, len(xs)):
            roc += (xs[i] - xs[i-1]) * (ys[i] + ys[i-1]) / 2.0
        # calculate PR area under curve
        thr = np.unique(y_score)
        prec_list, rec_list = [], []
        for t in thr:
            pred = (y_score >= t).astype(int)
            tp, fp, tn, fn = confusion_counts(pred, y_true)
            prec = safe_div(tp, tp + fp)
            rec  = safe_div(tp, tp + fn)
            prec_list.append(prec); rec_list.append(rec)
        pr = 0.0
        order = np.argsort(rec_list)
        xs = np.array(rec_list)[order]; ys = np.array(prec_list)[order]
        for i in range(1, len(xs)):
            pr += (xs[i] - xs[i-1]) * (ys[i] + ys[i-1]) / 2.0
        return float(roc), float(max(0.0, min(1.0, pr)))

# calculate brier score (measures calibration quality)
def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = y_true.astype(float)
    p = y_prob.astype(float)
    return float(np.mean((p - y) ** 2))

# average the top-k logits from multiple crops per video
def topk_mean(logits: torch.Tensor, frac: float, kmin: int, kmax: int) -> torch.Tensor:
    if logits.ndim != 2:
        return logits.mean(dim=1)
    total = logits.size(1)
    if total <= 0:
        return logits.mean(dim=1)
    # determine how many crops to average
    k = max(1, int(round(total * frac)))
    k = max(k, kmin)
    k = min(k, min(kmax, total))
    if k >= total:
        return logits.mean(dim=1)
    # pick top k logits and average them
    topk_vals, _ = torch.topk(logits, k=k, dim=1)
    return topk_vals.mean(dim=1)

# find the best threshold based on policy (max f1 or min precision)
def pick_threshold_by_policy(
    probs: np.ndarray,
    labels: np.ndarray,
    policy: str = "max_f1",
    min_precision: float = 0.7,
) -> Dict[str, float]:
    thr_list = np.unique(probs)
    best = None

    # try each threshold to find the best one
    for thr in thr_list:
        pred = (probs >= thr).astype(int)
        tp, fp, tn, fn = confusion_counts(pred, labels)
        prec = safe_div(tp, tp + fp)
        rec  = safe_div(tp, tp + fn)
        f1   = 0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec)
        acc  = safe_div(tp + tn, len(labels))
        spec = safe_div(tn, tn + fp)
        bal_acc = 0.5 * (rec + spec)
        mcc_v = mcc(tp, fp, tn, fn)

        # check if this threshold is better based on policy
        if policy == "max_f1":
            chosen = (best is None) or (f1 > best["f1"]) or (np.isclose(f1, best["f1"]) and rec > best["rec"])
        else:
            # min_precision policy: keep precision high and maximize recall
            if prec < min_precision: 
                continue
            chosen = (best is None) or (rec > best["rec"]) or (np.isclose(rec, best["rec"]) and f1 > best["f1"])

        if chosen:
            best = {
                "thr": float(thr),
                "prec": float(prec),
                "rec": float(rec),
                "f1": float(f1),
                "acc": float(acc),
                "spec": float(spec),
                "bal_acc": float(bal_acc),
                "mcc": float(mcc_v),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            }

    # fallback if no valid threshold found
    if best is None:
        # use median probability as threshold
        t = float(np.median(probs))
        pred = (probs >= t).astype(int)
        tp, fp, tn, fn = confusion_counts(pred, labels)
        prec = safe_div(tp, tp + fp); rec = safe_div(tp, tp + fn)
        f1 = 0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec)
        acc = safe_div(tp + tn, len(labels))
        spec = safe_div(tn, tn + fp)
        bal_acc = 0.5 * (rec + spec)
        mcc_v = mcc(tp, fp, tn, fn)
        best = {"thr": t, "prec":prec, "rec":rec, "f1":f1, "acc":acc,
                "spec":spec, "bal_acc":bal_acc, "mcc":mcc_v, "tp":tp, "fp":fp, "tn":tn, "fn":fn}
    return best


# dataset class for loading video crops
class VideoCropDataset(Dataset):
    """
    Each item returns [K,3,224,224] crops stacked + label (float 0/1).
    root must have: root/real/<video_id>/*.jpg and root/fake/<video_id>/*.jpg
    """
    def __init__(self, root: Path, transform, k_per_video: int = 5, augment: bool = False):
        self.root = Path(root)
        self.transform = transform
        self.k = int(k_per_video)
        self.samples: List[Tuple[List[Path], int]] = []
        self.class_counts = {0: 0, 1: 0}
        self.labels: List[int] = []

        # load real and fake video folders
        cls_map = {"real": 0, "fake": 1}
        for cls_name, label in cls_map.items():
            cls_dir = self.root / cls_name
            if not cls_dir.exists():
                continue
            for video_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
                frames = sorted(f for f in video_dir.glob("*") if f.suffix.lower() in {".jpg",".jpeg",".png"})
                if frames:
                    self.samples.append((frames, label))
                    self.labels.append(label)
                    self.class_counts[label] += 1

        if not self.samples:
            raise RuntimeError(f"No crop folders found under {root}.")
        if not all(self.class_counts.values()):
            raise RuntimeError(f"Both classes must be present. counts={self.class_counts}")

        # setup data augmentation transforms
        self.augment = augment
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        ])

    def __len__(self): 
        return len(self.samples)

    # get k random crops from a video with its label
    def __getitem__(self, i):
        frames, label = self.samples[i]
        # sample k frames randomly
        if len(frames) >= self.k:
            chosen = random.sample(frames, self.k)
        else:
            chosen = random.choices(frames, k=self.k)

        # load and transform each frame
        imgs = []
        for path in chosen:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if self.augment:
                    img = self.aug(img)
                imgs.append(self.transform(img) if self.transform else img)
        # stack all crops into one tensor
        stacked = torch.stack(imgs, dim=0)  # [K,3,224,224]
        return stacked, torch.tensor(float(label), dtype=torch.float32)

# training configuration settings
@dataclass
class TrainConfig:
    train_crops: str = "data/crops/train"
    val_crops: str = "data/crops/val"
    out: str = "ml/artifacts/models/current/weights.pt"
    epochs: int = 10
    bs: int = 64
    lr: float = 1e-3
    seed: int = 42
    deterministic: bool = False
    k_per_video: int = 5
    keep_last: int = 5
    op_policy: str = "max_f1"          # "max_f1" or "min_precision"
    min_precision: float = 0.70
    scheduler: str = "cosine"          # "cosine" or "step"
    step_size: int = 5
    gamma: float = 0.1
    clip_norm: float = 1.0
    use_weighted_sampler: bool = True
    use_tensorboard: bool = False
    topk_frac: float = 0.5
    topk_min: int = 8
    topk_max: int = 32

# get python and torch version info
def env_versions() -> Dict[str, str]:
    import sys, torch, torchvision
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__ if hasattr(torchvision, "__version__") else "unknown",
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda if hasattr(torch.version, "cuda") else "unknown",
        "cudnn_version": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "unavailable",
        "platform": platform.platform(),
    }

# main training function
def make_transform():
    # standard image preprocessing for ResNet
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# create train and validation dataloaders
def build_loaders(cfg: TrainConfig, device: torch.device):
    tf = make_transform()
    train_ds = VideoCropDataset(Path(cfg.train_crops), tf, k_per_video=cfg.k_per_video, augment=True)
    val_ds   = VideoCropDataset(Path(cfg.val_crops), tf, k_per_video=cfg.k_per_video, augment=False)

    # use weighted sampler to handle class imbalance
    if cfg.use_weighted_sampler:
        # give more weight to underrepresented class
        class_count = np.array([train_ds.class_counts[0], train_ds.class_counts[1]], dtype=float)
        class_weight = class_count.sum() / (2.0 * class_count)
        sample_weight = [class_weight[label] for label in train_ds.labels]
        sampler = WeightedRandomSampler(weights=sample_weight, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=cfg.bs, sampler=sampler,
                                  num_workers=4 if device.type=="cuda" else 0,
                                  pin_memory=(device.type=="cuda"), persistent_workers=(device.type=="cuda"))
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.bs, shuffle=True,
                                  num_workers=4 if device.type=="cuda" else 0,
                                  pin_memory=(device.type=="cuda"), persistent_workers=(device.type=="cuda"))
    val_loader = DataLoader(val_ds, batch_size=cfg.bs, shuffle=False,
                            num_workers=4 if device.type=="cuda" else 0,
                            pin_memory=(device.type=="cuda"), persistent_workers=(device.type=="cuda"))
    return train_ds, val_ds, train_loader, val_loader

# build the ResNet model for binary classification
def build_model(device: torch.device) -> nn.Module:
    model = resnet18(weights=None)
    # replace final layer for binary output
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model.to(device)

# calibrate the model output using temperature scaling
def temperature_scaling(logits: torch.Tensor, labels: np.ndarray, steps=300, lr=0.1, device="cpu") -> float:
    # find optimal temperature parameter
    T = torch.nn.Parameter(torch.ones(1, device=device))
    opt = torch.optim.LBFGS([T], lr=lr, max_iter=steps, line_search_fn="strong_wolfe")
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    logits = logits.to(device)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(logits / T.clamp_min(1e-3), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp_min(1e-3).cpu())

# evaluate model on validation set
@torch.no_grad()
def eval_on_loader(model: nn.Module, loader: DataLoader, device: torch.device, k_per_video: int,
                   profile: bool=False, frac: float=0.5, kmin: int=8, kmax: int=32):
    model.eval()
    probs_all: List[float] = []
    labels_all: List[int] = []
    logits_all: List[float] = []
    t0 = time.perf_counter()
    seen = 0

    # go through all batches
    for x, y in loader:
        bs = x.size(0)
        x = x.to(device, non_blocking=True)
        # run model on all crops and aggregate
        logits = model(x.view(-1, *x.shape[-3:])).squeeze(1).view(bs, k_per_video)
        agg_logits = topk_mean(logits, frac, kmin, kmax)
        probs = torch.sigmoid(agg_logits)
        probs_all.extend(probs.detach().cpu().tolist())
        logits_all.extend(agg_logits.detach().cpu().tolist())
        labels_all.extend((y >= 0.5).long().cpu().tolist())
        seen += bs
    # calculate performance metrics
    t1 = time.perf_counter()
    latency_ms = ((t1 - t0) / max(seen,1)) * 1000.0
    throughput = seen / max((t1 - t0), 1e-9)
    return (np.asarray(probs_all, dtype=float),
            np.asarray(labels_all, dtype=int),
            np.asarray(logits_all, dtype=float),
            latency_ms, throughput)

# main training loop
def train(cfg: TrainConfig):
    # setup random seed and device
    set_seed(cfg.seed, cfg.deterministic)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", DEVICE)

    # build model and dataloaders
    train_ds, val_ds, train_loader, val_loader = build_loaders(cfg, DEVICE)
    model = build_model(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    opt = optim.AdamW(model.parameters(), lr=cfg.lr)
    # setup learning rate scheduler
    if cfg.scheduler == "cosine":
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs,1))
    else:
        sched = optim.lr_scheduler.StepLR(opt, step_size=cfg.step_size, gamma=cfg.gamma)

    # mixed precision training for GPU
    scaler = torch.amp.GradScaler(device="cuda", enabled=(DEVICE.type == "cuda"))

    # create output directories and paths
    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_path.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_path.with_name("training_metrics.json")
    csv_path = out_path.with_name("training_metrics.csv")
    calib_path = out_path.with_name("calibration.json")
    config_path = out_path.with_name("config.json")

    # save configuration for reproducibility
    config_blob = {**asdict(cfg), "env": env_versions(),
                   "train_counts": train_ds.class_counts, "val_counts": val_ds.class_counts}
    config_path.write_text(json.dumps(config_blob, indent=2))

    # setup tensorboard logging if enabled
    writer = None
    if cfg.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(out_path.parent / "tb"))
        except Exception as e:
            print("[warn] TensorBoard not available:", e)

    # load previous training history if exists
    history: List[Dict] = []
    if metrics_path.exists():
        try:
            history = json.loads(metrics_path.read_text())
        except Exception:
            history = []

    # create CSV file with headers
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch","train_loss","val_f1","val_prec","val_rec","val_acc","val_spec","val_bal_acc",
                        "val_mcc","roc_auc","pr_auc","brier","thr","latency_ms","throughput","lr","T"])

    # track best model based on chosen metric
    best_key = "val_f1" if cfg.op_policy == "max_f1" else "val_rec"
    best_val = -1.0
    best_epoch = 0

    try:
        # training loop for each epoch
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            running = 0.0
            tp = fp = tn = fn = 0

            # train on each batch
            for step, (x, y) in enumerate(train_loader, start=1):
                bs = x.size(0)
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                # forward pass with mixed precision
                with torch.amp.autocast(device_type="cuda", enabled=(DEVICE.type=="cuda")):
                    logits = model(x.view(-1, *x.shape[-3:])).squeeze(1).view(bs, cfg.k_per_video)
                    logits_mean = topk_mean(logits, cfg.topk_frac, cfg.topk_min, cfg.topk_max)
                    raw_loss = loss_fn(logits_mean, y)
                    # apply class weights to handle imbalance
                    w_real = train_ds.class_counts[0]; w_fake = train_ds.class_counts[1]
                    if w_real <= 0 or w_fake <= 0: raise RuntimeError("Invalid class counts")
                    ratio = (w_fake / w_real) if w_real < w_fake else (w_real / w_fake)
                    weight_real = torch.tensor(min(max(ratio, 2.5), 4.0) if w_real < w_fake else 1.0, device=y.device)
                    weight_fake = torch.tensor(min(max(ratio, 2.5), 4.0) if w_real > w_fake else 1.0, device=y.device)
                    class_w = torch.where(y < 0.5, weight_real, weight_fake)
                    loss = (raw_loss * class_w).mean()

                # backward pass with gradient clipping
                scaler.scale(loss).backward()
                if cfg.clip_norm and cfg.clip_norm > 0:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
                scaler.step(opt)
                scaler.update()
                running += loss.item() * bs

                # track training accuracy
                with torch.no_grad():
                    probs = torch.sigmoid(logits_mean)
                    preds = (probs >= 0.5)
                    targets = (y >= 0.5)
                    tp += torch.logical_and(preds, targets).sum().item()
                    fp += torch.logical_and(preds, ~targets).sum().item()
                    tn += torch.logical_and(~preds, ~targets).sum().item()
                    fn += torch.logical_and(~preds, targets).sum().item()

            # update learning rate
            sched.step()

            # calculate training metrics
            train_loss = running / len(train_ds)
            train_prec = safe_div(tp, tp + fp)
            train_rec  = safe_div(tp, tp + fn)
            train_acc  = safe_div(tp + tn, tp + tn + fp + fn)

            # run validation and calibration
            probs, labels, logits, latency_ms, throughput = eval_on_loader(
                model, val_loader, DEVICE, cfg.k_per_video, profile=True,
                frac=cfg.topk_frac, kmin=cfg.topk_min, kmax=cfg.topk_max
            )
            # apply temperature scaling to calibrate probabilities
            T = temperature_scaling(torch.from_numpy(logits), labels, steps=300, lr=0.1, device=DEVICE)
            val_probs = torch.sigmoid(torch.from_numpy(logits) / T).cpu().numpy().astype(float)

            # find best threshold using policy
            policy = "max_f1" if cfg.op_policy == "max_f1" else "min_precision"
            best_point = pick_threshold_by_policy(val_probs, labels, policy=policy, min_precision=cfg.min_precision)
            thr = best_point["thr"]

            # calculate validation metrics at chosen threshold
            pred_val = (val_probs >= thr).astype(int)
            tp_v, fp_v, tn_v, fn_v = confusion_counts(pred_val, labels)
            prec_v = safe_div(tp_v, tp_v + fp_v)
            rec_v  = safe_div(tp_v, tp_v + fn_v)
            f1_v   = 0.0 if (prec_v + rec_v)==0 else (2*prec_v*rec_v)/(prec_v+rec_v)
            acc_v  = safe_div(tp_v + tn_v, len(labels))
            spec_v = safe_div(tn_v, tn_v + fp_v)
            bal_acc_v = 0.5 * (rec_v + spec_v)
            mcc_v = mcc(tp_v, fp_v, tn_v, fn_v)
            roc_auc, pr_auc = roc_pr_auc(labels, val_probs)
            brier = brier_score(labels, val_probs)

            # save metrics for this epoch
            row = {
                "epoch": epoch,
                "train_loss": round(train_loss,6),
                "val_f1": round(f1_v,6),
                "val_prec": round(prec_v,6),
                "val_rec": round(rec_v,6),
                "val_acc": round(acc_v,6),
                "val_spec": round(spec_v,6),
                "val_bal_acc": round(bal_acc_v,6),
                "val_mcc": round(mcc_v,6),
                "roc_auc": round(roc_auc,6),
                "pr_auc": round(pr_auc,6),
                "brier": round(brier,6),
                "thr": round(float(thr),6),
                "latency_ms": round(latency_ms,3),
                "throughput": round(throughput,3),
                "lr": float(sched.get_last_lr()[0]) if hasattr(sched, "get_last_lr") else float(cfg.lr),
                "T": round(T,6),
                "tp": tp_v, "fp": fp_v, "tn": tn_v, "fn": fn_v,
            }
            # print epoch summary
            print(f"[epoch {epoch}] train_loss={row['train_loss']:.4f} "
                  f"val_f1={row['val_f1']:.4f} prec={row['val_prec']:.4f} rec={row['val_rec']:.4f} "
                  f"roc_auc={row['roc_auc']:.3f} pr_auc={row['pr_auc']:.3f} thr={row['thr']:.3f} "
                  f"T={row['T']:.3f} latency={row['latency_ms']:.2f}ms vid throughput={row['throughput']:.2f}/s")

            # save metrics to json and csv
            history.append(row)
            metrics_path.write_text(json.dumps(history, indent=2))
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([row[k] for k in ["epoch","train_loss","val_f1","val_prec","val_rec","val_acc","val_spec",
                                              "val_bal_acc","val_mcc","roc_auc","pr_auc","brier","thr",
                                              "latency_ms","throughput","lr","T"]])

            # log to tensorboard if enabled
            if writer:
                writer.add_scalar("train/loss", train_loss, epoch)
                writer.add_scalar("val/f1", f1_v, epoch)
                writer.add_scalar("val/precision", prec_v, epoch)
                writer.add_scalar("val/recall", rec_v, epoch)
                writer.add_scalar("val/roc_auc", roc_auc, epoch)
                writer.add_scalar("val/pr_auc", pr_auc, epoch)
                writer.add_scalar("val/brier", brier, epoch)
                writer.add_scalar("val/threshold", thr, epoch)
                writer.add_scalar("system/latency_ms_per_video", latency_ms, epoch)
                writer.add_scalar("system/throughput_videos_per_s", throughput, epoch)

            # save current model weights
            torch.save(model.state_dict(), out_path)
            # check if this is the best model so far
            key_val = row["val_f1"] if cfg.op_policy == "max_f1" else row["val_rec"]
            if key_val > best_val:
                best_val = key_val
                best_epoch = epoch
                # save best model
                torch.save(model.state_dict(), out_path.with_name("best.pt"))
                # save calibration info for best model
                calib_blob = {
                    "type": "temperature_scaling",
                    "T": row["T"],
                    "threshold": row["thr"],
                    "val_counts": val_ds.class_counts,
                    "val_metrics_at_thr": {
                        "precision": row["val_prec"],
                        "recall": row["val_rec"],
                        "f1": row["val_f1"],
                        "accuracy": row["val_acc"],
                        "specificity": row["val_spec"],
                        "balanced_accuracy": row["val_bal_acc"],
                        "mcc": row["val_mcc"],
                        "roc_auc": row["roc_auc"],
                        "pr_auc": row["pr_auc"],
                        "brier": row["brier"],
                        "tp": row["tp"], "fp": row["fp"], "tn": row["tn"], "fn": row["fn"],
                    },
                    "k_per_video": cfg.k_per_video,
                    "policy": cfg.op_policy,
                    "min_precision": cfg.min_precision,
                    "epoch": epoch,
                }
                calib_path.write_text(json.dumps(calib_blob, indent=2))

            # save checkpoint and clean up old ones
            ckpt_path = checkpoint_dir / f"weights_epoch{epoch:03d}.pt"
            torch.save(model.state_dict(), ckpt_path)
            # keep only the last N checkpoints
            ckpts = sorted(checkpoint_dir.glob("weights_epoch*.pt"))
            if len(ckpts) > cfg.keep_last:
                for p in ckpts[:-cfg.keep_last]:
                    try: p.unlink()
                    except Exception: pass

    except KeyboardInterrupt:
        print("\n[warn] Training interrupted by user.")

    finally:
        # save final metrics
        metrics_path.write_text(json.dumps(history, indent=2))
        if writer: writer.close()
        # print summary
        print(f"[done] Best epoch={best_epoch}, best {best_key}={best_val:.4f}. "
              f"Weights: {out_path}, best: {out_path.with_name('best.pt')}. "
              f"Metrics: {metrics_path}, CSV: {csv_path}, Calibration: {calib_path}, Config: {config_path}")

# command line argument parser
def parse_args() -> TrainConfig:
    ap = argparse.ArgumentParser()
    # data paths
    ap.add_argument("--train_crops", default="data/crops/train")
    ap.add_argument("--val_crops", default="data/crops/val")
    # training hyperparameters
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    # reproducibility
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", action="store_true")
    # model settings
    ap.add_argument("--k", type=int, default=5, help="crops per video")
    ap.add_argument("--keep_last", type=int, default=5)
    ap.add_argument("--out", default="ml/artifacts/models/current/weights.pt")
    # threshold selection policy
    ap.add_argument("--policy", choices=["max_f1","min_precision"], default="max_f1")
    ap.add_argument("--min_precision", type=float, default=0.70)
    # learning rate scheduler
    ap.add_argument("--scheduler", choices=["cosine","step"], default="cosine")
    ap.add_argument("--step_size", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.1)
    # gradient clipping
    ap.add_argument("--clip_norm", type=float, default=1.0)
    # top-k aggregation
    ap.add_argument("--topk_frac", type=float, default=0.5, help="Fraction of crops per video to keep when averaging logits.")
    ap.add_argument("--topk_min", type=int, default=8, help="Minimum crops for top-k mean.")
    ap.add_argument("--topk_max", type=int, default=32, help="Maximum crops for top-k mean.")
    # sampling and logging
    ap.add_argument("--no_weighted_sampler", action="store_true")
    ap.add_argument("--tensorboard", action="store_true")
    args = ap.parse_args()

    return TrainConfig(
        train_crops=args.train_crops,
        val_crops=args.val_crops,
        out=args.out,
        epochs=args.epochs,
        bs=args.bs,
        lr=args.lr,
        seed=args.seed,
        deterministic=bool(args.deterministic),
        k_per_video=args.k,
        keep_last=args.keep_last,
        op_policy=args.policy,
        min_precision=args.min_precision,
        scheduler=args.scheduler,
        step_size=args.step_size,
        gamma=args.gamma,
        clip_norm=args.clip_norm,
        topk_frac=args.topk_frac,
        topk_min=args.topk_min,
        topk_max=args.topk_max,
        use_weighted_sampler=not args.no_weighted_sampler,
        use_tensorboard=bool(args.tensorboard),
    )

if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
