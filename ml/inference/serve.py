# ml/inference/serve.py
from __future__ import annotations
from pathlib import Path
import json, cv2, hashlib, time, torch
import numpy as np

from .faces import FaceAligner
from .detector import DetModel
from . import model as det_model  

# global variables to hold loaded model and settings
_model_loaded = False
_model_info: dict = {}
_calibration: dict = {}
_face: FaceAligner | None = None
_model: DetModel | None = None
_DEFAULT_DEVICE = torch.device("cpu")

# figure out which device to use (GPU or CPU)
def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# calculate file hash for versioning
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

# load model weights and calibration settings from disk
def load(model_dir: str | Path, device: str | None = None):
    # load calibration file if available
    calib = model_dir / "calibration.json"
    global _calibration
    if calib.exists():
        with open(calib, "r") as f:
            _calibration = json.load(f)
        print("[serve] LOADED calibration:", _calibration)
    else:
        _calibration = {}

    global _model, _model_info, _face, _model_loaded, _DEFAULT_DEVICE
    model_dir = Path(model_dir)
    weights = model_dir / "weights.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Missing weights: {weights}")

    # setup device preference
    desired_device = _resolve_device(device)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if desired_device.type == "cuda" else ["CPUExecutionProvider"]
    ctx_id = 0 if desired_device.type == "cuda" else -1
    
    # initialize face detection with GPU if available
    try:
        _face = FaceAligner(target_size=224, margin=20, providers=providers, ctx_id=ctx_id)
    except Exception as exc:
        print(f"[serve] GPU face aligner init failed ({exc}); falling back to CPU.")
        desired_device = torch.device("cpu")
        _face = FaceAligner(target_size=224, margin=20, providers=["CPUExecutionProvider"], ctx_id=-1)

    # initialize the detection model
    try:
        _model = DetModel(device=str(desired_device))
    except Exception as exc:
        print(f"[serve] GPU model init failed ({exc}); falling back to CPU.")
        desired_device = torch.device("cpu")
        _model = DetModel(device="cpu")

    # load model weights from checkpoint
    try:
        sd = torch.load(weights, map_location=desired_device, weights_only=True)
    except TypeError:
        sd = torch.load(weights, map_location=desired_device)
    _model.load_state_dict(sd)     
    _model.eval()

    # store model metadata for tracking
    stat = weights.stat()
    _model_info = {
        "name": "resnet18-baseline",
        "source": "trained",
        "weights_path": str(weights),
        "weights_bytes": stat.st_size,
        "weights_mtime": int(stat.st_mtime),
        "weights_sha16": _sha256(weights),
        "created_at": time.strftime("%Y-%m-%d"),
        "schema_version": 1,
    }
    _DEFAULT_DEVICE = desired_device
    _model_loaded = True
    print("[serve] LOADED model:", json.dumps(_model_info, indent=2))

# extract frames from video at specified rate
def _sample_frames(video_path: str | Path, fps_target: float = 1.0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    # calculate frame sampling interval
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps_target)))
    frames, idx = [], 0
    # read and sample frames
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append((idx, frame))
        idx += 1
    cap.release()
    return frames, int(src_fps)

# analyze video and predict if it's real or fake
def predict(video_path: str | Path, device: str | torch.device | None = None) -> dict:
    global _model, _face
    if not _model_loaded or _model is None or _face is None:
        raise RuntimeError("Model not loaded. Call load() first.")

    # determine which device to use for inference
    target = _resolve_device(device) if device else _DEFAULT_DEVICE
    if target.type == "cuda" and not torch.cuda.is_available():
        target = torch.device("cpu")
    if target.type != _model.device.type or target.index != getattr(_model.device, "index", None):
        _model.to(target)
    device_for_run = target

    # extract frames from video (1 per second)
    frames, src_fps = _sample_frames(video_path, fps_target=1.0)

    # find and align all faces in sampled frames
    crops_bgr, crop_frame_indices = [], []
    for idx, frame in frames:
        for f in _face.detect_and_align(frame):
            crops_bgr.append(f["crop"])
            crop_frame_indices.append(idx)

    # run model on all face crops and combine results
    probs: list[float] = []
    agg_logit: float | None = None
    agg_used = "topk_mean"
    if crops_bgr:
        # get predictions for each face crop
        logits = det_model.logits_crops(_model._model, crops_bgr, device=device_for_run)
        logits_np = logits.cpu().numpy().astype(float)

        # aggregate crop predictions using top-k averaging
        agg_cfg = _calibration.get("agg", {"type": "topk_mean", "frac": 0.30, "k_min": 8, "k_max": 32})
        if isinstance(agg_cfg, dict):
            frac = float(agg_cfg.get("frac", 0.30))
            k_min = int(agg_cfg.get("k_min", 8))
            k_max = int(agg_cfg.get("k_max", 32))
        else:
            frac, k_min, k_max = 0.30, 8, 32
        # select top k most confident predictions
        k = max(k_min, min(k_max, int(round(len(logits_np) * frac))))
        k = max(1, min(k, len(logits_np)))
        idx = np.argpartition(logits_np, -k)[-k:]
        agg_logit = float(logits_np[idx].mean())
        agg_used = f"topk_mean(k={k})"

        # apply temperature scaling for calibration
        T = float(_calibration.get("T", 1.0)) if _calibration.get("type") == "temperature_scaling" else 1.0
        vid_prob = float(torch.sigmoid(torch.tensor(agg_logit) / T).item()) if agg_logit is not None else 0.5
        probs = torch.sigmoid(logits / T).cpu().numpy().astype(float).tolist()

        # determine label based on threshold
        thr = float(_calibration.get("threshold", 0.5))
        label_balanced = "fake" if vid_prob >= thr else "real"
        label_strict   = "fake" if vid_prob >= max(0.8, thr) else "real"
    else:
        # no faces detected in video
        T = 1.0
        vid_prob = 0.50
        label_strict   = "fake"
        label_balanced = "fake"
        agg_used = "none"


    # save sample face crops for debugging
    debug = []
    out_dir = Path(video_path).parent / "debug_crops"
    out_dir.mkdir(exist_ok=True, parents=True)
    for i, crop in enumerate(crops_bgr[:6]):
        out_p = out_dir / f"crop_{i:02d}.jpg"
        cv2.imwrite(str(out_p), crop)
        debug.append(str(out_p))
    
    # package all results into a structured response
    return {
        "probability": round(vid_prob, 4),
        "label_balanced": label_balanced,
        "label_strict":   label_strict,
        "summary": {
            "source_fps": src_fps,
            "sampled_frames": len(frames),
            "faces_total": len(crops_bgr),
            "saved_crops": len(debug),
        },
        "per_crop": probs[:20],
        "debug": {
            "T": T,
            "n_crops": len(probs),
            "agg": agg_used,
            "agg_logit": agg_logit,
            "video_prob": vid_prob,
        },
        "explain": {"notes": "insightface detect+align + classifier (CPU)"},
        "model_info": _model_info,
    }