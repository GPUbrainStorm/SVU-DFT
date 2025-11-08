from __future__ import annotations
from pathlib import Path
import argparse, json, math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Union
import numpy as np
import torch
import matplotlib.pyplot as plt

# font choices for clean chart rendering
FONT_STACK = ["Segoe UI", "Roboto", "DejaVu Sans"]


# load training metrics from json file
def load_metrics(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing training metrics file: {path}")
    data = json.loads(path.read_text())
    if not isinstance(data, list) or not data:
        raise ValueError(f"Metrics file {path} is empty or invalid.")
    return data


# extract final layer weights from the model checkpoint
def load_fc_weights(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing weights file: {path}")
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location="cpu")
    if "fc.weight" not in sd:
        raise KeyError("State dict does not contain 'fc.weight'.")
    # reshape weights into a square grid for visualization
    w = sd["fc.weight"].squeeze(0).cpu().numpy()
    side = math.ceil(math.sqrt(w.shape[0]))
    padded = np.zeros(side * side, dtype=np.float32)
    padded[: w.shape[0]] = w
    return padded.reshape(side, side)


# container for organized metric data
@dataclass
class MetricsSummary:
    metrics_sorted: list[dict]
    epochs: list[float]
    metric_keys: list[str]
    matrix: np.ndarray
    skipped_constant: list[str]


# organize and filter metrics for visualization
def _prepare_metrics(metrics: list[dict]) -> MetricsSummary:
    # sort by epoch number
    metrics_sorted = sorted(metrics, key=lambda m: float(m["epoch"]))
    epochs = [float(m["epoch"]) for m in metrics_sorted]
    metric_keys: list[str] = []
    metric_rows: list[np.ndarray] = []
    skipped_constant: list[str] = []
    # gather all available metric keys
    all_keys = set()
    for row in metrics_sorted:
        all_keys.update(row.keys())
    all_keys.discard("epoch")
    # process each metric
    for key in sorted(all_keys):
        values_accum = []
        valid = True
        for row in metrics_sorted:
            if key not in row:
                valid = False
                break
            try:
                values_accum.append(float(row[key]))
            except (TypeError, ValueError):
                valid = False
                break
        if not valid or not values_accum:
            continue
        values = np.asarray(values_accum, dtype=float)
        # skip metrics that don't change across epochs
        if np.allclose(values, values[0]):
            skipped_constant.append(key)
            continue
        metric_keys.append(key)
        metric_rows.append(values)
    # combine all metric series into one matrix
    matrix = (
        np.vstack(metric_rows) if metric_rows else np.zeros((0, len(metrics_sorted)), dtype=float)
    )
    return MetricsSummary(
        metrics_sorted=metrics_sorted,
        epochs=epochs,
        metric_keys=metric_keys,
        matrix=matrix,
        skipped_constant=skipped_constant,
    )


# smooth out jagged curves for better visualization
def _catmull_rom_interp(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    # handle edge cases
    if np.unique(x).size < 2 or x_new.size == 0:
        return np.full_like(x_new, y[0] if y.size else 0.0, dtype=float)
    # use linear interpolation for small datasets
    if x.size < 4:
        return np.interp(x_new, x, y)

    # sort and remove duplicate x values
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]

    uniq_mask = np.append([True], np.diff(x_sorted) > 0)
    x_unique = x_sorted[uniq_mask]
    y_unique = y_sorted[uniq_mask]
    if x_unique.size < 2:
        return np.full_like(x_new, y_unique[0], dtype=float)
    if x_unique.size < 4:
        return np.interp(x_new, x_unique, y_unique)

    # catmull-rom spline calculation for smooth curves
    def catmull_point(p0, p1, p2, p3, t):
        return 0.5 * (
            (2 * p1)
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t
        )

    # interpolate each target point
    result = np.empty_like(x_new, dtype=float)
    for idx, target in enumerate(x_new):
        if target <= x_unique[0]:
            result[idx] = y_unique[0]
            continue
        if target >= x_unique[-1]:
            result[idx] = y_unique[-1]
            continue
        right = np.searchsorted(x_unique, target)
        left = max(right - 1, 0)
        left = min(left, x_unique.size - 2)
        x0_idx = max(left - 1, 0)
        x3_idx = min(left + 2, x_unique.size - 1)
        x0, x1, x2, x3 = x_unique[[x0_idx, left, left + 1, x3_idx]]
        y0, y1, y2, y3 = y_unique[[x0_idx, left, left + 1, x3_idx]]
        span = x2 - x1
        if span <= 0:
            result[idx] = y1
            continue
        t = (target - x1) / span
        result[idx] = catmull_point(y0, y1, y2, y3, t)
    return result


# create smooth curves for better chart appearance
def _smooth_metric_series(epochs: list[float], series: list[float], resolution: int = 200) -> dict[str, list[float]]:
    x = np.asarray(epochs, dtype=float)
    y = np.asarray(series, dtype=float)
    if x.size < 2:
        return {"epochs": x.tolist(), "values": y.tolist()}
    # interpolate to higher resolution for smooth lines
    x_dense = np.linspace(x.min(), x.max(), resolution, dtype=float)
    y_dense = _catmull_rom_interp(x, y, x_dense)
    return {"epochs": x_dense.tolist(), "values": y_dense.tolist()}

# increase resolution of weight heatmap for smoother display
def _upsample_grid(grid: np.ndarray, factor: int = 4) -> np.ndarray:
    if grid.ndim != 2 or factor <= 1 or min(grid.shape) < 2:
        return grid.copy()
    rows, cols = grid.shape
    # interpolate columns first
    orig_cols = np.arange(cols, dtype=float)
    target_cols = np.linspace(0, cols - 1, (cols - 1) * factor + 1, dtype=float)
    col_interp = np.empty((rows, target_cols.size), dtype=float)
    for r in range(rows):
        col_interp[r, :] = np.interp(target_cols, orig_cols, grid[r, :])
    # then interpolate rows
    orig_rows = np.arange(rows, dtype=float)
    target_rows = np.linspace(0, rows - 1, (rows - 1) * factor + 1, dtype=float)
    dense = np.empty((target_rows.size, target_cols.size), dtype=float)
    for c in range(target_cols.size):
        dense[:, c] = np.interp(target_rows, orig_rows, col_interp[:, c])
    return dense

# build complete json payload for interactive visualizations
def build_payload(data: Union[MetricsSummary, list[dict]], weights: np.ndarray) -> dict:
    summary = data if isinstance(data, MetricsSummary) else _prepare_metrics(data)
    epochs = summary.epochs
    metric_keys = summary.metric_keys
    metric_matrix = summary.matrix
    skipped_constant = summary.skipped_constant
    metric_rows_full = summary.metrics_sorted

    # prepare raw metric series
    metrics_raw_series = {
        key: metric_matrix[idx].astype(float).tolist() for idx, key in enumerate(metric_keys)
    }
    # generate smoothed versions for better charts
    smoothed_series = {key: _smooth_metric_series(epochs, metrics_raw_series[key]) for key in metric_keys}
    smooth_epochs = smoothed_series[metric_keys[0]]["epochs"] if metric_keys else []
    smooth_values = {key: smoothed_series[key]["values"] for key in metric_keys}

    # upsample weight matrix for smoother heatmap
    weights_smooth = _upsample_grid(weights, factor=5)
    weights_axes = {
        "raw": {
            "x": list(range(weights.shape[1])),
            "y": list(range(weights.shape[0])),
        },
        "smooth": {
            "x": np.linspace(0, weights.shape[1] - 1, weights_smooth.shape[1]).tolist(),
            "y": np.linspace(0, weights.shape[0] - 1, weights_smooth.shape[0]).tolist(),
        },
    }

    # build the complete payload with metadata
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "epoch_count": len(epochs),
            "metric_count": len(metric_keys),
            "fc_weight_shape": list(map(int, weights.shape)),
        },
        "metrics": {
            "epochs": epochs,
            "keys": metric_keys,
            "raw": {
                "epochs": epochs,
                "series": metrics_raw_series,
            },
            "smooth": {
                "epochs": smooth_epochs,
                "series": smooth_values,
            },
            "skipped_constant": skipped_constant,
            "value_range": [
                float(metric_matrix.min()) if metric_matrix.size else 0.0,
                float(metric_matrix.max()) if metric_matrix.size else 0.0,
            ],
        },
        "weights": {
            "raw": {
                "values": weights.tolist(),
                "axes": weights_axes["raw"],
                "shape": list(map(int, weights.shape)),
                "value_range": [float(weights.min()), float(weights.max())],
            },
            "smooth": {
                "values": weights_smooth.tolist(),
                "axes": weights_axes["smooth"],
                "shape": list(map(int, weights_smooth.shape)),
                "value_range": [float(weights_smooth.min()), float(weights_smooth.max())],
            },
        },
    }

    # helper to collect and smooth numeric series by category
    def collect_numeric_series(keys: list[str]) -> dict:
        result = {}
        for key in keys:
            values = []
            valid = True
            for row in metric_rows_full:
                v = row.get(key)
                if v is None:
                    valid = False
                    break
                try:
                    values.append(float(v))
                except (TypeError, ValueError):
                    valid = False
                    break
            if valid and values:
                smooth = _smooth_metric_series(epochs, values)
                result[key] = {
                    "raw": values,
                    "smooth": smooth["values"],
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
        return result

    # organize metrics by category for easier access
    train_line_keys = sorted(k for k in metric_rows_full[0].keys() if k.startswith("train_"))
    val_line_keys = sorted(k for k in metric_rows_full[0].keys() if k.startswith("val_"))
    system_keys = [k for k in ("thr", "T", "latency_ms", "throughput", "lr") if k in metric_rows_full[0]]
    confusion_keys = [k for k in ("tp", "fp", "tn", "fn") if k in metric_rows_full[0]]

    # add categorized line charts and latest snapshot
    payload["metrics"]["lines"] = {
        "train": collect_numeric_series(train_line_keys),
        "val": collect_numeric_series(val_line_keys),
        "system": collect_numeric_series(system_keys),
        "confusion": collect_numeric_series(confusion_keys),
    }
    payload["metrics"]["latest_snapshot"] = metric_rows_full[-1]
    return payload


# generate static png visualization with all charts
def render_static(summary: MetricsSummary, weights: np.ndarray, out_path: Path) -> None:
    epochs = summary.epochs
    rows = summary.metrics_sorted

    # helper to extract a single metric series
    def series_for(key: str):
        vals = []
        for row in rows:
            if key not in row:
                return None
            try:
                vals.append(float(row[key]))
            except (TypeError, ValueError):
                return None
        return np.asarray(vals, dtype=float) if vals else None

    # find first available metric from a list of options
    def first_series(*keys: str):
        for key in keys:
            if not key:
                continue
            series = series_for(key)
            if series is not None:
                return series
        return None

    # setup clean font rendering
    font_rc = {
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    }

    # create multi-panel figure with all training charts
    with plt.rc_context(font_rc):
        fig = plt.figure(figsize=(15, 12))
        gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.2], hspace=0.35, wspace=0.25)

        # define all subplots
        ax_train = fig.add_subplot(gs[0, 0])
        ax_val = fig.add_subplot(gs[0, 1])
        ax_oper = fig.add_subplot(gs[1, 0])
        ax_sys = fig.add_subplot(gs[1, 1])
        ax_conf = fig.add_subplot(gs[2, 0])
        ax_lr = fig.add_subplot(gs[2, 1])
        ax_weights = fig.add_subplot(gs[3, :])

        # plot training metrics
        train_loss = first_series("train_loss", "loss")
        val_acc = series_for("val_acc")
        val_prec = series_for("val_prec")
        val_rec = series_for("val_rec")
        lines = []
        for series, label, color, style in [
            (train_loss, "Train Loss", "#ff6b6b", "-"),
            (val_acc, "Val Accuracy", "#576574", "--"),
            (val_prec, "Val Precision", "#1dd1a1", "-."),
            (val_rec, "Val Recall", "#54a0ff", ":"),
        ]:
            if series is not None:
                lines.append(ax_train.plot(epochs, series, label=label, color=color, linestyle=style)[0])
        if lines:
            ax_train.set_title("Training Metrics")
            ax_train.set_ylim(0, 1.1)
            ax_train.set_xlabel("Epoch")
            ax_train.set_ylabel("Value")
            ax_train.grid(alpha=0.2)
            ax_train.legend(loc="best", fontsize=8)
        else:
            ax_train.text(0.5, 0.5, "No metrics logged", ha="center", va="center")
            ax_train.axis("off")

        # plot validation quality metrics
        val_acc = series_for("val_acc")
        val_spec = series_for("val_spec")
        val_bal_acc = series_for("val_bal_acc")
        val_mcc = series_for("val_mcc")
        roc_auc = series_for("roc_auc")
        pr_auc = series_for("pr_auc")
        brier = series_for("brier")
        plotted = False
        for series, label, color, style in [
            (val_acc, "Accuracy", "#576574", "-"),
            (val_spec, "Specificity", "#00cec9", "--"),
            (val_bal_acc, "Balanced Acc.", "#ff9f43", "-."),
            (val_mcc, "MCC", "#341f97", ":"),
            (roc_auc, "ROC AUC", "#0abde3", "-"),
            (pr_auc, "PR AUC", "#e58e26", "--"),
            (brier, "Brier", "#c44569", "-."),
        ]:
            if series is not None:
                ax_val.plot(epochs, series, label=label, color=color, linestyle=style)
                plotted = True
        if plotted:
            ax_val.set_title("Validation Quality Metrics")
            ax_val.set_ylim(0, 1.05)
            ax_val.set_xlabel("Epoch")
            ax_val.set_ylabel("Score")
            ax_val.grid(alpha=0.2)
            ax_val.legend(loc="best", fontsize=8)
        else:
            ax_val.text(0.5, 0.5, "No validation metrics", ha="center", va="center")
            ax_val.axis("off")

        # plot threshold and temperature over time
        thr = series_for("thr")
        temp = series_for("T")
        plotted = False
        if thr is not None:
            ax_oper.plot(epochs, thr, label="Threshold", color="#ee5253")
            plotted = True
        if temp is not None:
            ax_oper.plot(epochs, temp, label="Temperature", color="#5f27cd")
            plotted = True
        if plotted:
            ax_oper.set_title("Operating Point")
            ax_oper.set_xlabel("Epoch")
            ax_oper.grid(alpha=0.2)
            ax_oper.legend(loc="best", fontsize=8)
        else:
            ax_oper.text(0.5, 0.5, "No operating data", ha="center", va="center")
            ax_oper.axis("off")

        # plot learning rate schedule
        lr_series = series_for("lr")
        if lr_series is not None and len(lr_series):
            ax_lr.plot(epochs, lr_series, color="#1dd1a1")
            ax_lr.set_yscale("log")
            ax_lr.set_title("Learning Rate (log scale)")
            ax_lr.set_xlabel("Epoch")
            ax_lr.set_ylabel("LR")
            ax_lr.grid(alpha=0.2)
        else:
            ax_lr.text(0.5, 0.5, "No LR data", ha="center", va="center")
            ax_lr.text(0.5, 0.5, "No LR data", ha="center", va="center")
            ax_lr.axis("off")

        # plot system performance metrics
        latency = series_for("latency_ms")
        throughput = series_for("throughput")
        plotted = False
        if latency is not None:
            ax_sys.plot(epochs, latency, label="Latency (ms/video)", color="#ff9ff3")
            plotted = True
        if throughput is not None:
            ax_sys.plot(epochs, throughput, label="Throughput (videos/s)", color="#48dbfb")
            plotted = True
        if plotted:
            ax_sys.set_title("System Performance")
            ax_sys.set_xlabel("Epoch")
            ax_sys.grid(alpha=0.2)
            ax_sys.legend(loc="best", fontsize=8)
        else:
            ax_sys.text(0.5, 0.5, "No system data", ha="center", va="center")
            ax_sys.axis("off")

        # plot confusion matrix from latest epoch
        tp_series = series_for("tp")
        fp_series = series_for("fp")
        tn_series = series_for("tn")
        fn_series = series_for("fn")
        if all(s is not None and len(s) for s in (tp_series, fp_series, tn_series, fn_series)):
            latest_tp = tp_series[-1]
            latest_fp = fp_series[-1]
            latest_tn = tn_series[-1]
            latest_fn = fn_series[-1]
            matrix = np.array([[latest_tn, latest_fp],
                               [latest_fn, latest_tp]], dtype=float)
            im_conf = ax_conf.imshow(matrix, cmap="Blues")
            ax_conf.set_xticks([0, 1])
            ax_conf.set_xticklabels(["Actual Real", "Actual Fake"])
            ax_conf.set_yticks([0, 1])
            ax_conf.set_yticklabels(["Predicted Real", "Predicted Fake"])
            for (i, j), val in np.ndenumerate(matrix):
                ax_conf.text(j, i, int(val), ha="center", va="center", color="black", fontsize=10)
            ax_conf.set_title("Confusion Matrix (Latest Epoch)")
            fig.colorbar(im_conf, ax=ax_conf, fraction=0.046, pad=0.04)
        else:
            ax_conf.text(0.5, 0.5, "No confusion data", ha="center", va="center")
            ax_conf.axis("off")

        # render final layer weight heatmap
        im = ax_weights.imshow(weights, cmap="coolwarm")
        ax_weights.set_title("Final FC Weight Heatmap")
        ax_weights.set_xlabel("Flattened Feature X")
        ax_weights.set_ylabel("Flattened Feature Y")
        fig.colorbar(im, ax=ax_weights, fraction=0.046, pad=0.04)

        # save the complete figure
        fig.suptitle("Training Overview", fontsize=16)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
    print(f"[visualize] saved heatmap image -> {out_path}")


# get default paths relative to project structure
def resolve_defaults() -> tuple[Path, Path, Path, Path]:
    root = Path(__file__).resolve().parents[2]
    metrics = root / "ml" / "artifacts" / "models" / "current" / "training_metrics.json"
    weights = root / "ml" / "artifacts" / "models" / "current" / "weights.pt"
    img_out = root / "media" / "reports" / "training_heatmap.png"
    json_out = root / "media" / "reports" / "training_heatmap.json"
    return metrics, weights, img_out, json_out


# main entry point for visualization script
def main():
    default_metrics, default_weights, default_image_out, default_json_out = resolve_defaults()
    # setup command line arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(default_metrics))
    ap.add_argument("--weights", default=str(default_weights))
    ap.add_argument(
        "--out",
        dest="out_image",
        default=str(default_image_out),
        help="Path for the static heatmap PNG.",
    )
    ap.add_argument(
        "--out-image",
        dest="out_image",
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--out-json",
        default=str(default_json_out),
        help="Path for the interactive payload JSON.",
    )
    ap.add_argument(
        "--skip-static",
        action="store_true",
        help="Skip generating the static PNG heatmap.",
    )
    args = ap.parse_args()

    # load training data and model weights
    metrics = load_metrics(Path(args.metrics))
    weights = load_fc_weights(Path(args.weights))
    summary = _prepare_metrics(metrics)

    # generate static png visualization
    if not args.skip_static:
        image_path = Path(args.out_image)
        render_static(summary, weights, image_path)

    # build and save interactive json payload
    payload = build_payload(summary, weights)

    json_path = Path(args.out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"[visualize] saved interactive payload -> {json_path}")


if __name__ == "__main__":
    main()