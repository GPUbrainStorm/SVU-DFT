# ml/train/prepare_crops_gpu.py
from __future__ import annotations
from pathlib import Path
import argparse, cv2, json, os, sys, time

# prefer GPU providers for insightface and keep logs quiet
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")  # quiet
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")  # faster init on recent drivers

try:
    import onnxruntime as ort
    _avail = getattr(ort, "get_available_providers", lambda: [])()
except Exception:
    _avail = []
PROVIDERS_GPU_FIRST = ["CUDAExecutionProvider", "CPUExecutionProvider"]
PROVIDERS = PROVIDERS_GPU_FIRST if "CUDAExecutionProvider" in _avail else ["CPUExecutionProvider"]

# face aligner helper
from ml.inference.faces import FaceAligner  # uses insightface/onnxruntime under the hood

def sample_frames(path: Path, fps_target=1.0):
    # read the video and grab roughly fps_target evenly spaced frames
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): return [], 0.0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / max(fps_target, 1e-6))))
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if idx % step == 0:
            frames.append((idx, frame))
        idx += 1
    cap.release()
    return frames, float(src_fps)

def main():
    # parse CLI arguments so we can change sources without editing code
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/videos/train", help="root with real/ and fake/")
    ap.add_argument("--dst", default="data/crops/train", help="output root for crops (grouped per video)")
    ap.add_argument("--fps", type=float, default=1.0, help="sampling fps")
    ap.add_argument("--max_crops", type=int, default=32, help="cap crops per video")
    ap.add_argument("--det_size", type=int, nargs=2, default=[640, 640], help="insightface detector input")
    args = ap.parse_args()

    src = Path(args.src); dst = Path(args.dst)
    # make sure real/fake folders always exist
    (dst / "real").mkdir(parents=True, exist_ok=True)
    (dst / "fake").mkdir(parents=True, exist_ok=True)

    print(f"ORT providers available: {_avail}")
    print(f"Using providers: {PROVIDERS}")

    # build the face aligner with the chosen provider list
    fa = FaceAligner(target_size=224, providers=PROVIDERS, det_size=tuple(args.det_size), margin=20)

    meta = []
    # track how long it takes to see GPU benefit
    n_vid, n_crops = 0, 0
    t0 = time.time()

    # walk both class folders and harvest crops per video
    for cls in ("real", "fake"):
        in_root = src / cls
        if not in_root.exists(): 
            continue
        for vid in sorted(in_root.iterdir()):
            # skip files that are not videos
            if not vid.is_file() or vid.suffix.lower() not in (".mp4", ".mov", ".mkv", ".avi"):
                continue

            frames, _ = sample_frames(vid, fps_target=args.fps)
            if not frames:
                print(f"[{cls}] {vid.name} -> 0 crops (cannot read)")
                continue

            saved = 0
            out_dir = (dst / cls / vid.stem)
            out_dir.mkdir(parents=True, exist_ok=True)

            # process each sampled frame with the insightface pipeline
            for fidx, frame in frames:
                faces = fa.detect_and_align(frame)  # list of dicts with "crop" (224x224, BGR)
                for k, f in enumerate(faces):
                    crop = f["crop"]
                    out_name = f"crop_f{fidx:05d}_{k:02d}.jpg"
                    out_path = out_dir / out_name
                    cv2.imwrite(str(out_path), crop)

                    # keep a manifest so training scripts can relink crops to videos later
                    meta.append({
                        "cls": cls,
                        "video": str(vid),
                        "video_id": vid.stem,
                        "frame": int(fidx),
                        "out": str(out_path)
                    })
                    saved += 1
                    n_crops += 1
                    if saved >= args.max_crops:
                        break
                if saved >= args.max_crops:
                    break

            n_vid += 1
            print(f"[{cls}] {vid.name} -> {saved} crops")

    # write meta.json so training jobs know what was generated
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    dt = time.time() - t0
    print(f"\nDone. Total crops saved: {n_crops}")
    print(f"Videos processed: {n_vid} | Avg crops/video: {0 if n_vid==0 else n_crops/max(n_vid,1):.2f}")
    print(f"Elapsed: {dt:.1f}s  ({(n_crops/max(dt,1e-6)):.1f} crops/s)")

if __name__ == "__main__":
    # keep a graceful fallback when CUDA execution provider fails
    try:
        main()
    except Exception as e:
        print("[WARN] GPU path failed; retrying on CPU only. Error:", repr(e))
        PROVIDERS[:] = ["CPUExecutionProvider"]
        main()
