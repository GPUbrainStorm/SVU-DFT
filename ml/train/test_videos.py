
from __future__ import annotations
from pathlib import Path
import argparse, json, math, os, django, sys
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    matthews_corrcoef,
    balanced_accuracy_score,
    brier_score_loss,
)

from django.conf import settings

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "mysite.settings")
sys.path.insert(0, str(ROOT))
django.setup()

from ml.inference import serve
from dft_app.models import Video, AnalysisResult


# Helpers that keep file outputs organized
def ensure_dir(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path):
    ensure_dir(path)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# Save matplotlib figures and close them when done
def save_fig(fig, path: Path):
    ensure_dir(path)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Accept only common video formats
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg"}


# Walk folders and emit each video with its label
def iter_videos(root: Path):
    for cls in ("real", "fake"):
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        for vid in sorted(cls_dir.glob("*")):
            if not vid.is_file():
                continue
            if vid.suffix.lower() not in VIDEO_EXTS:
                print(f"[test] Skipping non-video file: {vid}")
                continue
            yield vid, cls


# Load calibration metadata when it exists
def load_calibration(model_dir: Path) -> dict:
    calib_path = Path(model_dir) / "calibration.json"
    if calib_path.exists():
        try:
            return json.loads(calib_path.read_text())
        except Exception:
            return {}
    return {}


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# Turn logits into calibrated probabilities
def apply_calibration(result: dict, calib: dict) -> tuple[float, float, float]:
    """
    Returns (prob_calibrated, threshold, T).
    - If raw logit is available in the result, apply temperature scaling: prob = sigmoid(logit / T).
    - Otherwise, fall back to result['probability'] (assumed calibrated by the service).
    - Threshold comes from calibration.json if present.
    """
    T = float(calib.get("T", 1.0))
    thr = float(calib.get("threshold", 0.5))

    # Try a handful of key paths because services name logits differently
    logit = None
    for key_path in [
        ("logit",),
        ("score_logit",),
        ("meta", "logit"),
        ("raw", "logit"),
        ("summary", "logit"),
    ]:
        cur = result
        ok = True
        for k in key_path:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            logit = float(cur)
            break

    if logit is not None and math.isfinite(logit):
        prob = float(sigmoid(logit / max(T, 1e-6)))
    else:
        # Fall back to whatever probability the API already returns
        prob = float(result.get("probability", 0.0))

    return prob, thr, T


# Load the model once and lean on CUDA when possible
def ensure_loaded(model_dir: Path, prefer_cuda: bool = True):
    if prefer_cuda:
        try:
            serve.load(model_dir, device="cuda")
            return "cuda"
        except Exception:
            serve.load(model_dir, device="cpu")
            return "cpu"
    serve.load(model_dir, device="cpu")
    return "cpu"


# Evaluate every video and capture metrics plus plots
def evaluate(videos_root: Path, model_dir: Path, out_dir: Path):
    out_dir = Path(out_dir)
    device_used = ensure_loaded(model_dir, prefer_cuda=True)
    calib = load_calibration(model_dir)

    rows = []
    y_true, y_pred_bin, y_scores = [], [], []
    TP = FP = TN = FN = 0

    # Walk the dataset and track each prediction with metadata
    for video_path, label in iter_videos(videos_root):
        try:
            # Ask for logits when the API supports them
            result = serve.predict(video_path, device=device_used, return_logits=True)  # type: ignore
        except TypeError:
            result = serve.predict(video_path, device=device_used)
        except Exception:
            result = serve.predict(video_path, device="cpu")
            device_used = "cpu"

        prob, thr, T = apply_calibration(result, calib)
        pred = "fake" if prob >= thr else "real"
        actual_bin = 1 if label == "fake" else 0
        pred_bin = 1 if pred == "fake" else 0

        # Update basic confusion counters
        if pred_bin == 1 and actual_bin == 1: TP += 1
        elif pred_bin == 1 and actual_bin == 0: FP += 1
        elif pred_bin == 0 and actual_bin == 0: TN += 1
        else: FN += 1

        y_true.append(actual_bin)
        y_pred_bin.append(pred_bin)
        y_scores.append(prob)

        rows.append({
            "video": str(video_path),
            "actual": label,
            "predicted": pred,
            "probability": round(prob, 6),
            "threshold": round(thr, 6),
            "T": round(T, 6),
            "faces": result.get("summary", {}).get("faces_total"),
            "frames": result.get("summary", {}).get("sampled_frames"),
        })
        video_obj = Video.objects.create(name=video_path.name, result=pred)
        AnalysisResult.objects.create(video=video_obj, payload=result)
        print(f"[test] {video_path.name} -> predicted={pred} ({prob:.3f}) actual={label}")

    # Move predictions into numpy so metrics are easy to compute
    y_true_np = np.array(y_true, dtype=int)
    y_pred_np = np.array(y_pred_bin, dtype=int)
    y_scores_np = np.array(y_scores, dtype=float)

    total = int(len(y_true_np))
    correct = int(np.sum(y_pred_np == y_true_np))
    accuracy = correct / total if total else 0.0

    # Treat the fake label as the positive class
    TP = int(TP); FP = int(FP); TN = int(TN); FN = int(FN)
    precision_pos = TP / (TP + FP) if (TP + FP) else 0.0
    recall_pos = TP / (TP + FN) if (TP + FN) else 0.0
    specificity = TN / (TN + FP) if (TN + FP) else 0.0
    mcc = matthews_corrcoef(y_true_np, y_pred_np) if total and (TP+TN+FP+FN) else 0.0
    bal_acc = balanced_accuracy_score(y_true_np, y_pred_np) if total else 0.0
    brier = brier_score_loss(y_true_np, y_scores_np) if total else None

    precision_scores = recall_scores = f1_scores = support = None
    roc_auc = pr_auc = None
    roc_curve_data = pr_curve_data = None
    if total and len(np.unique(y_true_np)) > 1:
        precision_scores, recall_scores, f1_scores, support = precision_recall_fscore_support(
            y_true_np, y_pred_np, labels=[1, 0], zero_division=0
        )
        try:
            roc_auc = roc_auc_score(y_true_np, y_scores_np)
            fpr, tpr, roc_thr = roc_curve(y_true_np, y_scores_np)
            roc_curve_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": roc_thr.tolist()}
        except ValueError:
            roc_auc = None
        try:
            pr_auc = average_precision_score(y_true_np, y_scores_np)
            pr_p, pr_r, pr_thr = precision_recall_curve(y_true_np, y_scores_np)
            # precision_recall_curve returns N thresholds but N+1 precision/recall values
            pr_curve_data = {
                "precision": pr_p.tolist(),
                "recall": pr_r.tolist(),
                "thresholds": pr_thr.tolist()
            }
        except ValueError:
            pr_auc = None

    # Macro averages stay zero when only one class appears
    macro_f1 = float(np.mean(f1_scores)) if f1_scores is not None else 0.0
    precision_per_class = precision_scores.tolist() if precision_scores is not None else [precision_pos, specificity]
    recall_per_class = recall_scores.tolist() if recall_scores is not None else [recall_pos, specificity]
    f1_per_class = f1_scores.tolist() if f1_scores is not None else [macro_f1, macro_f1]
    support_per_class = support.tolist() if support is not None else [int(np.sum(y_true_np==1)), int(np.sum(y_true_np==0))]

    # Build a confusion matrix for plotting
    cm = confusion_matrix(y_true_np, y_pred_np, labels=[1,0])  # rows list fake then real

    # Sweep thresholds from 0 to 1 to understand precision and recall tradeoffs
    thr_list = np.linspace(0, 1, 1001)
    sweep = []
    for t in thr_list:
        pred_b = (y_scores_np >= t).astype(int)
        TP_s = int(np.sum((pred_b == 1) & (y_true_np == 1)))
        FP_s = int(np.sum((pred_b == 1) & (y_true_np == 0)))
        TN_s = int(np.sum((pred_b == 0) & (y_true_np == 0)))
        FN_s = int(np.sum((pred_b == 0) & (y_true_np == 1)))
        prec_s = TP_s / (TP_s + FP_s) if (TP_s + FP_s) else 0.0
        rec_s  = TP_s / (TP_s + FN_s) if (TP_s + FN_s) else 0.0
        f1_s = (2*prec_s*rec_s)/(prec_s+rec_s) if (prec_s+rec_s)>0 else 0.0
        acc_s = (TP_s + TN_s) / max(TP_s + TN_s + FP_s + FN_s, 1)
        spec_s = TN_s / (TN_s + FP_s) if (TN_s + FP_s) else 0.0
        mcc_s = 0.0
        denom = math.sqrt((TP_s+FP_s)*(TP_s+FN_s)*(TN_s+FP_s)*(TN_s+FN_s)) if (TP_s+FP_s)*(TP_s+FN_s)*(TN_s+FP_s)*(TN_s+FN_s) > 0 else 0.0
        if denom > 0:
            mcc_s = ((TP_s*TN_s) - (FP_s*FN_s)) / denom
        sweep.append((t, prec_s, rec_s, f1_s, acc_s, spec_s, mcc_s))
    sweep_arr = np.array(sweep, dtype=float)

    # Bucket scores so we can draw a reliability diagram
    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(y_scores_np, bins) - 1  # maps to ten bins
    frac_pos, counts, bin_centers = [], [], []
    for b in range(len(bins)-1):
        idx = (bin_ids == b)
        count = int(np.sum(idx))
        counts.append(count)
        if count > 0:
            frac = float(np.mean(y_true_np[idx]))
        else:
            frac = float('nan')
        frac_pos.append(frac)
        bin_centers.append(float((bins[b] + bins[b+1]) / 2.0))

    # Build a JSON blob with counts, metrics, and curve data
    summary = {
        "counts": {
            "total": int(total),
            "correct": int(correct),
            "incorrect": int(total - correct),
            "TP": TP, "FP": FP, "TN": TN, "FN": FN,
        },
        "metrics": {
            "accuracy": float(accuracy),
            "precision_pos": float(precision_pos),
            "recall_pos": float(recall_pos),
            "specificity": float(specificity),
            "macro_f1": float(macro_f1),
            "balanced_accuracy": float(bal_acc),
            "mcc": float(mcc),
            "brier": None if brier is None else float(brier),
            "roc_auc": None if roc_auc is None else float(roc_auc),
            "pr_auc": None if pr_auc is None else float(pr_auc),
        },
        "per_class": {
            "order": ["fake(1)", "real(0)"],
            "precision": precision_per_class,
            "recall": recall_per_class,
            "f1": f1_per_class,
            "support": support_per_class,
        },
        "calibration_used": {
            "T": float(calib.get("T", 1.0)),
            "threshold": float(calib.get("threshold", 0.5)),
            "agg": calib.get("agg", None),
        },
        "device_used": device_used,
        "videos": rows,
        "curves": {
            "roc": roc_curve_data,
            "pr": pr_curve_data,
            "threshold_sweep": {
                "thresholds": sweep_arr[:,0].tolist(),
                "precision": sweep_arr[:,1].tolist(),
                "recall": sweep_arr[:,2].tolist(),
                "f1": sweep_arr[:,3].tolist(),
                "accuracy": sweep_arr[:,4].tolist(),
                "specificity": sweep_arr[:,5].tolist(),
                "mcc": sweep_arr[:,6].tolist(),
            },
            "reliability": {
                "bin_centers": bin_centers,
                "frac_pos": frac_pos,
                "counts": counts,
            }
        }
    }

    # Save the report to disk
    save_json(summary, out_dir / "test_report.json")

    # Build each diagnostic plot used in the report
    # Per-video probabilities scatter
    fig = plt.figure(figsize=(10, 4))
    xs = np.arange(total)
    plt.scatter(xs, y_scores_np, s=20)  # default Matplotlib color
    thr = float(calib.get("threshold", 0.5))
    plt.axhline(thr, linestyle="--", linewidth=1, label=f"thr={thr:.2f}")
    plt.ylim(0, 1)
    plt.xlabel("Video index")
    plt.ylabel("Fake probability")
    plt.title("Per-video Fake Probabilities")
    plt.legend()
    save_fig(fig, out_dir / "per_video_probs.png")

    # Confusion matrix heatmap
    fig = plt.figure(figsize=(4, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix (rows: fake, real)")
    plt.xticks([0,1], ["fake", "real"])
    plt.yticks([0,1], ["fake", "real"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    save_fig(fig, out_dir / "confusion_matrix.png")

    # ROC curve
    if roc_curve_data is not None:
        fig = plt.figure(figsize=(5, 5))
        fpr = np.array(roc_curve_data["fpr"])
        tpr = np.array(roc_curve_data["tpr"])
        plt.plot(fpr, tpr, linewidth=2)
        plt.plot([0,1], [0,1], linestyle="--", linewidth=1)
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title(f"ROC (AUC={roc_auc:.3f})")
        save_fig(fig, out_dir / "roc_curve.png")

    # Precision-recall curve
    if pr_curve_data is not None:
        fig = plt.figure(figsize=(5, 5))
        pr_p = np.array(pr_curve_data["precision"])
        pr_r = np.array(pr_curve_data["recall"])
        plt.plot(pr_r, pr_p, linewidth=2)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"PR (AP={pr_auc:.3f})")
        save_fig(fig, out_dir / "pr_curve.png")

    # Score histogram for each class
    fig = plt.figure(figsize=(8, 4))
    pos_scores = y_scores_np[y_true_np == 1]
    neg_scores = y_scores_np[y_true_np == 0]
    bins = np.linspace(0, 1, 21)
    plt.hist(neg_scores, bins=bins, alpha=0.5, label="real")
    plt.hist(pos_scores, bins=bins, alpha=0.5, label="fake")
    plt.xlabel("Fake probability")
    plt.ylabel("Count")
    plt.title("Score Distribution by Class")
    plt.legend()
    save_fig(fig, out_dir / "score_hist.png")

    # Reliability diagram
    fig = plt.figure(figsize=(5, 5))
    valid = ~np.isnan(summary["curves"]["reliability"]["frac_pos"])
    x = np.array(summary["curves"]["reliability"]["bin_centers"])
    y = np.array(summary["curves"]["reliability"]["frac_pos"])
    x = x[~np.isnan(y)]
    y = y[~np.isnan(y)]
    plt.plot([0,1], [0,1], linestyle="--", linewidth=1)
    plt.plot(x, y, marker="o", linewidth=2)
    plt.xlabel("Predicted probability")
    plt.ylabel("Empirical positive rate")
    plt.title("Reliability Diagram")
    plt.xlim(0,1); plt.ylim(0,1)
    save_fig(fig, out_dir / "reliability.png")

    # Threshold sweep showing F1
    fig = plt.figure(figsize=(6, 4))
    plt.plot(sweep_arr[:,0], sweep_arr[:,3], linewidth=2)
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.title("F1 vs Threshold")
    save_fig(fig, out_dir / "f1_vs_threshold.png")

    # Threshold sweep showing precision and recall
    fig = plt.figure(figsize=(6, 4))
    plt.plot(sweep_arr[:,0], sweep_arr[:,1], linewidth=2, label="Precision")
    plt.plot(sweep_arr[:,0], sweep_arr[:,2], linewidth=2, label="Recall")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision / Recall vs Threshold")
    plt.legend()
    save_fig(fig, out_dir / "precision_recall_vs_threshold.png")

    print(f"[test] Saved report and plots under: {out_dir}")
# Allow running the script directly from the CLI
def main():
    ap = argparse.ArgumentParser(description="Run batch inference on test videos with calibrated outputs and rich reporting.")
    ap.add_argument("--videos", default="data/videos/tests", help="Root folder containing real/ and fake/ subfolders.")
    ap.add_argument("--model", default="ml/artifacts/models/current", help="Folder with weights + calibration.")
    ap.add_argument("--out_dir", default="media/reports", help="Directory to save JSON summary and plots.")
    args = ap.parse_args()

    videos_root = Path(args.videos).resolve()
    model_dir = Path(args.model).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not videos_root.exists():
        raise FileNotFoundError(f"Videos root not found: {videos_root}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    evaluate(videos_root, model_dir, out_dir)


if __name__ == "__main__":
    main()
