# ml/train/prepare_crops_grouped.py
from __future__ import annotations
from pathlib import Path
import argparse, cv2, os, sys
from typing import Iterable, Tuple
# face aligner helper
from ml.inference.faces import FaceAligner

# iterate all videos inside real/fake folders (supports nested splits)
def iter_videos(src_root: Path) -> Iterable[Tuple[str, Path]]:
    """
    Yields (label, video_path) for src_root/<split>/{real,fake}/*.mp4
    or src_root/{real,fake}/*.mp4 — works for both layouts.
    """
    labels = ["real", "fake"]
    # handle layout where real/fake live directly under src_root
    for lab in labels:
        base = src_root / lab
        if base.exists():
            for p in base.rglob("*"):
                if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}:
                    yield lab, p
    # also support nested layout such as split/{real,fake}
    for sub in src_root.iterdir() if src_root.exists() else []:
        if not sub.is_dir(): 
            continue
        for lab in labels:
            base = sub / lab
            if base.exists():
                for p in base.rglob("*"):
                    if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}:
                        yield lab, p

def sample_frames(path: Path, fps_target: float):
    # read the video and keep frames at roughly the requested fps
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[WARN] cannot open: {path}")
        return []
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / max(fps_target, 1e-6))))
    idx, out = 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            out.append((idx, frame))
        idx += 1
    cap.release()
    return out

def main():
    # parse CLI arguments for source, destination, and sampling setup
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="e.g. data/videos/train or data/videos/val")
    ap.add_argument("--dst", required=True, help="e.g. data/crops/train or data/crops/val")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--max_crops", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    # build the face aligner (CPU by default)
    fa = FaceAligner(target_size=args.size)

    total_saved = 0
    per_video_counts = []

    # walk through each video, sample frames, and save crops
    for label, vid_path in iter_videos(src):
        video_stem = vid_path.stem
        out_dir = dst / label / video_stem
        out_dir.mkdir(parents=True, exist_ok=True)

        frames = sample_frames(vid_path, args.fps)
        saved = 0

        for _, frame in frames:
            faces = fa.detect_and_align(frame)  # list of dicts with "crop" (BGR)
            for f in faces:
                crop = f["crop"]
                out_p = out_dir / f"{video_stem}_crop_{saved:04d}.jpg"
                cv2.imwrite(str(out_p), crop)
                saved += 1
                total_saved += 1
                if saved >= args.max_crops:
                    break
            if saved >= args.max_crops:
                break

        per_video_counts.append((str(vid_path), saved))
        print(f"[{label}] {vid_path.name} -> {saved} crops")

    print(f"\nDone. Total crops saved: {total_saved}")
    # show a short summary for monitoring
    kept = sum(c for _, c in per_video_counts)
    vids = len(per_video_counts)
    print(f"Videos processed: {vids} | Avg crops/video: {kept / max(vids,1):.2f}")

if __name__ == "__main__":
    main()
