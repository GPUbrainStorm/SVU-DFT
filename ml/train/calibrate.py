# ml/train/calibrate.py  —  video-level calibration
from __future__ import annotations

import argparse, csv, json, platform, random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

# set random seed for reproducible calibration
def set_seed(seed: int = 42, deterministic: bool = False):
    import torch.backends.cudnn as cudnn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = deterministic
    cudnn.benchmark = not deterministic

# calculate confusion matrix counts
def confusion_counts(pred: np.ndarray, y: np.ndarray) -> Tuple[int,int,int,int]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn

def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0

def mcc(tp, fp, tn, fn) -> float:
    num = (tp * tn) - (fp * fn)
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return float(num) / (den ** 0.5) if den else 0.0

def roc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float,float]:
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))
    except Exception:
        # fallback to simple numpy loops when sklearn is missing
        thr = np.unique(y_score)
        # build ROC curve
        tpr, fpr = [], []
        for t in thr:
            pred = (y_score >= t).astype(int)
            tp, fp, tn, fn = confusion_counts(pred, y_true)
            tpr.append(safe_div(tp, tp + fn)); fpr.append(safe_div(fp, fp + tn))
        roc = 0.0
        order = np.argsort(fpr)
        xs, ys = np.array(fpr)[order], np.array(tpr)[order]
        for i in range(1, len(xs)):
            roc += (xs[i] - xs[i-1]) * (ys[i] + ys[i-1]) / 2.0
        # build PR curve
        precs, recs = [], []
        for t in thr:
            pred = (y_score >= t).astype(int)
            tp, fp, tn, fn = confusion_counts(pred, y_true)
            precs.append(safe_div(tp, tp + fp)); recs.append(safe_div(tp, tp + fn))
        pr = 0.0
        order = np.argsort(recs)
        xs, ys = np.array(recs)[order], np.array(precs)[order]
        for i in range(1, len(xs)):
            pr += (xs[i] - xs[i-1]) * (ys[i] + ys[i-1]) / 2.0
        return float(roc), float(max(0.0, min(1.0, pr)))

def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    # measure how close probabilities are to actual labels
    y = y_true.astype(float); p = y_prob.astype(float)
    return float(np.mean((p - y) ** 2))

def topk_mean(logits: torch.Tensor, frac: float, kmin: int, kmax: int) -> torch.Tensor:
    # average only the strongest crops per video
    if logits.ndim != 2:
        return logits.mean(dim=1)
    total = logits.size(1)
    if total <= 0:
        return logits.mean(dim=1)
    k = max(1, int(round(total * frac)))
    k = max(k, kmin)
    k = min(k, min(kmax, total))
    if k >= total:
        return logits.mean(dim=1)
    topk_vals, _ = torch.topk(logits, k=k, dim=1)
    return topk_vals.mean(dim=1)

def pick_threshold_by_policy(
    probs: np.ndarray,
    labels: np.ndarray,
    policy: str = "max_f1",
    min_precision: float = 0.70,
) -> Dict[str, float]:
    # sweep candidate thresholds and pick one that matches the chosen policy
    thr_list = np.unique(probs)
    best = None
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

        if policy == "max_f1":
            chosen = (best is None) or (f1 > best["f1"]) or (np.isclose(f1, best["f1"]) and rec > best["rec"])
        else:
            if prec < min_precision:
                continue
            chosen = (best is None) or (rec > best["rec"]) or (np.isclose(rec, best["rec"]) and f1 > best["f1"])

        if chosen:
            best = {
                "thr": float(thr), "prec": float(prec), "rec": float(rec), "f1": float(f1),
                "acc": float(acc), "spec": float(spec), "bal_acc": float(bal_acc), "mcc": float(mcc_v),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            }

    if best is None:
        t = float(np.median(probs))
        pred = (probs >= t).astype(int)
        tp, fp, tn, fn = confusion_counts(pred, labels)
        prec = safe_div(tp, tp + fp); rec = safe_div(tp, tp + fn)
        f1 = 0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec)
        acc = safe_div(tp + tn, len(labels))
        spec = safe_div(tn, tn + fp); bal_acc = 0.5 * (rec + spec); mcc_v = mcc(tp, fp, tn, fn)
        best = {"thr": t, "prec":prec, "rec":rec, "f1":f1, "acc":acc,
                "spec":spec, "bal_acc":bal_acc, "mcc":mcc_v, "tp":tp, "fp":fp, "tn":tn, "fn":fn}
    return best

# dataset for video-level crops without augmentation
class VideoCropDataset(Dataset):
    """
    Same structure used by train_enhanced: root/{real,fake}/<video_id>/*.jpg
    Each item returns stacked [K,3,224,224] crops (no augmentation) + label.
    """
    def __init__(self, root: Path, k_per_video: int = 5):
        self.root = Path(root)
        self.k = int(k_per_video)
        self.samples: List[Tuple[List[Path], int]] = []
        self.class_counts = {0: 0, 1: 0}

        tf_base = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        self.tf = tf_base

        for cls_name, label in (("real",0),("fake",1)):
            # walk each class directory and store every video folder with frames
            cls_dir = self.root / cls_name
            if not cls_dir.exists(): continue
            for video_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
                frames = sorted(f for f in video_dir.glob("*") if f.suffix.lower() in {".jpg",".jpeg",".png"})
                if frames:
                    self.samples.append((frames, label))
                    self.class_counts[label] += 1

        if not self.samples:
            raise RuntimeError(f"No crop folders found under {root}.")
        if not all(self.class_counts.values()):
            raise RuntimeError(f"Both classes must be present. counts={self.class_counts}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        frames, label = self.samples[i]
        if len(frames) >= self.k:
            chosen = random.sample(frames, self.k)
        else:
            chosen = random.choices(frames, k=self.k)
        # grab K crops, normalize them like training, then stack
        imgs = []
        for p in chosen:
            with Image.open(p) as img:
                img = img.convert("RGB")
                imgs.append(self.tf(img))
        stacked = torch.stack(imgs, dim=0)  # [K,3,224,224]
        return stacked, torch.tensor(float(label), dtype=torch.float32)

# build the resnet head used for calibration
def build_model(device: torch.device) -> nn.Module:
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m.to(device)

# fit a single temperature parameter to flatten logits
def temperature_scaling(logits: torch.Tensor, labels: np.ndarray, steps=300, lr=0.1, device="cpu") -> float:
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

@torch.no_grad()
# gather logits per video and return numpy arrays for metrics
def collect_video_logits(model: nn.Module, loader: DataLoader, device: torch.device, k_per_video: int,
                         frac: float, kmin: int, kmax: int):
    model.eval()
    logits_all: List[float] = []
    labels_all: List[int] = []
    for x, y in loader:
        bs = x.size(0)
        x = x.to(device, non_blocking=True)
        logits = model(x.view(-1, *x.shape[-3:])).squeeze(1).view(bs, k_per_video)
        agg = topk_mean(logits, frac, kmin, kmax)
        logits_all.extend(agg.detach().cpu().tolist())
        labels_all.extend((y >= 0.5).long().cpu().tolist())
    return np.asarray(logits_all, dtype=float), np.asarray(labels_all, dtype=int)

# calibration configuration
@dataclass
class CalibConfig:
    val_crops: str = "data/crops/val"
    weights: str = "ml/artifacts/models/current/best.pt"
    out_dir: str = "ml/artifacts/models/current"
    device: str = "cuda"
    seed: int = 42
    deterministic: bool = False
    k_per_video: int = 5
    bs: int = 64
    num_workers: int = 4
    policy: str = "max_f1"         # or "min_precision"
    min_precision: float = 0.70
    topk_frac: float = 0.5
    topk_min: int = 8
    topk_max: int = 32

def env_versions() -> Dict[str, str]:
    import sys, torch, torchvision
    # capture runtime versions so future runs are comparable
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch.__version__,
        "torchvision": getattr(torchvision, "__version__", "unknown"),
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", "unknown"),
        "cudnn_version": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "unavailable",
        "platform": platform.platform(),
    }

# main calibration routine
def run(cfg: CalibConfig):
    set_seed(cfg.seed, cfg.deterministic)
    DEVICE = torch.device(cfg.device if (cfg.device != "auto") else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    calib_path = out_dir / "calibration.json"
    metrics_json = out_dir / "calibration_metrics.json"
    metrics_csv  = out_dir / "calibration_metrics.csv"
    config_path  = out_dir / "config.json"

    # load validation crops once (both classes must exist)
    ds = VideoCropDataset(Path(cfg.val_crops), k_per_video=cfg.k_per_video)
    dl = DataLoader(
        ds, batch_size=cfg.bs, shuffle=False,
        num_workers=(cfg.num_workers if DEVICE.type=="cuda" else 0),
        pin_memory=(DEVICE.type=="cuda"),
        persistent_workers=(DEVICE.type=="cuda"),
    )

    # build the model and load the trained weights
    model = build_model(DEVICE)
    state = torch.load(cfg.weights, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    # gather logits per video so we can calibrate at video level
    logits_np, labels = collect_video_logits(
        model, dl, DEVICE, cfg.k_per_video, cfg.topk_frac, cfg.topk_min, cfg.topk_max
    )
    logits_t = torch.from_numpy(logits_np).to(DEVICE, dtype=torch.float32)

    # run temperature scaling and convert logits to probabilities
    T = temperature_scaling(logits_t, labels, steps=300, lr=0.1, device=DEVICE)
    probs = torch.sigmoid(logits_t / T).cpu().numpy().astype(float)

    # pick the deployment threshold specified in config
    best = pick_threshold_by_policy(
        probs, labels, policy=("max_f1" if cfg.policy == "max_f1" else "min_precision"),
        min_precision=cfg.min_precision
    )
    thr = best["thr"]

    # compute final metrics at that threshold
    pred = (probs >= thr).astype(int)
    tp, fp, tn, fn = confusion_counts(pred, labels)
    prec = safe_div(tp, tp + fp); rec = safe_div(tp, tp + fn)
    f1 = 0.0 if (prec + rec)==0 else (2*prec*rec)/(prec+rec)
    acc = safe_div(tp + tn, len(labels))
    spec = safe_div(tn, tn + fp); bal_acc = 0.5 * (rec + spec); mcc_v = mcc(tp, fp, tn, fn)
    roc_auc, pr_auc = roc_pr_auc(labels, probs)
    brier = brier_score(labels, probs)

    # build curves for interactive charts
    thr_grid = np.unique(probs)
    curve_prec, curve_rec, curve_f1 = [], [], []
    for t in thr_grid:
        p = (probs >= t).astype(int)
        ttp, tfp, ttn, tfn = confusion_counts(p, labels)
        p_prec = safe_div(ttp, ttp + tfp); p_rec = safe_div(ttp, ttp + tfn)
        p_f1 = 0.0 if (p_prec + p_rec)==0 else (2*p_prec*p_rec)/(p_prec+p_rec)
        curve_prec.append(p_prec); curve_rec.append(p_rec); curve_f1.append(p_f1)

    # compute reliability bins for calibration plots
    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(probs, bins) - 1
    rel = []
    for b in range(len(bins)-1):
        idx = (bin_ids == b)
        if idx.any():
            mean_p = float(probs[idx].mean()); emp = float(labels[idx].mean()); cnt = int(idx.sum())
            rel.append({"bin_from": float(bins[b]), "bin_to": float(bins[b+1]),
                        "mean_prob": mean_p, "empirical_pos_rate": emp, "count": cnt})

    # save calibration.json in the same format as training outputs
    calib_blob = {
        "type": "temperature_scaling",
        "T": round(float(T), 6),
        "threshold": round(float(thr), 6),
        "val_counts": ds.class_counts,
        "val_metrics_at_thr": {
            "precision": round(prec,6), "recall": round(rec,6), "f1": round(f1,6),
            "accuracy": round(acc,6), "specificity": round(spec,6), "balanced_accuracy": round(bal_acc,6),
            "mcc": round(mcc_v,6), "roc_auc": round(roc_auc,6), "pr_auc": round(pr_auc,6),
            "brier": round(brier,6), "tp": tp, "fp": fp, "tn": tn, "fn": fn
        },
        "k_per_video": cfg.k_per_video,
        "policy": cfg.policy,
        "min_precision": cfg.min_precision,
    }
    calib_path.write_text(json.dumps(calib_blob, indent=2))

    # write metrics to json and csv so we can track runs over time
    row = {
        "val_f1": round(f1,6), "val_prec": round(prec,6), "val_rec": round(rec,6),
        "val_acc": round(acc,6), "val_spec": round(spec,6), "val_bal_acc": round(bal_acc,6),
        "val_mcc": round(mcc_v,6), "roc_auc": round(roc_auc,6), "pr_auc": round(pr_auc,6),
        "brier": round(brier,6), "thr": round(float(thr),6), "T": round(float(T),6),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }
    metrics_json.write_text(json.dumps(row, indent=2))
    if not metrics_csv.exists():
        with open(metrics_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["val_f1","val_prec","val_rec","val_acc","val_spec","val_bal_acc","val_mcc",
                        "roc_auc","pr_auc","brier","thr","T","tp","fp","tn","fn"])
    with open(metrics_csv, "a", newline="") as f:
        w = csv.writer(f); w.writerow([row[k] for k in
            ["val_f1","val_prec","val_rec","val_acc","val_spec","val_bal_acc","val_mcc",
             "roc_auc","pr_auc","brier","thr","T","tp","fp","tn","fn"]])

    # dump arrays used by the dashboard
    artifacts = {
        "thresholds": thr_grid.tolist(),
        "precision_vs_thr": curve_prec,
        "recall_vs_thr": curve_rec,
        "f1_vs_thr": curve_f1,
        "reliability_bins": rel,
        "scores": probs.tolist(),
        "labels": labels.astype(int).tolist(),
    }
    (out_dir / "calibration_artifacts.json").write_text(json.dumps(artifacts, indent=2))

    # update config.json with latest calibration info and env
    try:
        cfg_blob = {
            "calibration": asdict(cfg),
            "env": env_versions(),
            "val_counts": ds.class_counts,
            "weights": str(Path(cfg.weights).resolve())
        }
        # merge if a config.json already exists
        if config_path.exists():
            try:
                old = json.loads(config_path.read_text())
                old.update({"last_calibration": cfg_blob})
                config_path.write_text(json.dumps(old, indent=2))
            except Exception:
                config_path.write_text(json.dumps({"last_calibration": cfg_blob}, indent=2))
        else:
            config_path.write_text(json.dumps({"last_calibration": cfg_blob}, indent=2))
    except Exception:
        pass

    print(f"[calibrate] Saved: {calib_path}")
    print(f"[calibrate] Metrics: {metrics_json}, {metrics_csv}")
    print(f"[calibrate] Artifacts: {(out_dir / 'calibration_artifacts.json')}")

# parse CLI arguments
def parse_args() -> CalibConfig:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_crops", default="data/crops/val")
    ap.add_argument("--weights", default="ml/artifacts/models/current/best.pt")
    ap.add_argument("--out_dir", default="ml/artifacts/models/current")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--policy", choices=["max_f1","min_precision"], default="max_f1")
    ap.add_argument("--min_precision", type=float, default=0.70)
    ap.add_argument("--topk_frac", type=float, default=0.5)
    ap.add_argument("--topk_min", type=int, default=8)
    ap.add_argument("--topk_max", type=int, default=32)
    args = ap.parse_args()
    return CalibConfig(
        val_crops=args.val_crops,
        weights=args.weights,
        out_dir=args.out_dir,
        device=args.device,
        seed=args.seed,
        deterministic=bool(args.deterministic),
        k_per_video=args.k,
        bs=args.bs,
        num_workers=args.num_workers,
        policy=args.policy,
        min_precision=args.min_precision,
        topk_frac=args.topk_frac,
        topk_min=args.topk_min,
        topk_max=args.topk_max,
    )

if __name__ == "__main__":
    cfg = parse_args()
    run(cfg)
