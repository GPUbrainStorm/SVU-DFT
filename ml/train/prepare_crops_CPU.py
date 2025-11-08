from __future__ import annotations
from pathlib import Path
import argparse, cv2, json
from ml.inference.faces import FaceAligner

def sample_frames(path: Path, fps_target=1.0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): return []
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps_target)))
    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if idx % step == 0: frames.append((idx, frame))
        idx += 1
    cap.release()
    return frames

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/videos/train", help="root with real/ and fake/")
    ap.add_argument("--dst", default="data/crops/train", help="output root for crops")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--max_crops", type=int, default=32)
    args = ap.parse_args()

    src = Path(args.src); dst = Path(args.dst)
    out_real = dst / "real"; out_fake = dst / "fake"
    out_real.mkdir(parents=True, exist_ok=True); out_fake.mkdir(parents=True, exist_ok=True)

    fa = FaceAligner(target_size=224, margin=20)

    meta = []
    for cls in ["real", "fake"]:
        for vid in sorted((src / cls).glob("*")):
            if not vid.is_file(): continue
            frames = sample_frames(vid, fps_target=args.fps)
            saved = 0
            for fidx, frame in frames:
                faces = fa.detect_and_align(frame)
                for k, f in enumerate(faces):
                    crop = f["crop"]  # 224x224 BGR
                    name = f"{vid.stem}_f{fidx:05d}_{k:02d}.jpg"
                    out_dir = out_real if cls == "real" else out_fake
                    cv2.imwrite(str(out_dir / name), crop)
                    meta.append({"cls": cls, "video": str(vid), "frame": fidx, "out": str(out_dir / name)})
                    saved += 1
                    if saved >= args.max_crops: break
                if saved >= args.max_crops: break
            print(f"[{cls}] {vid.name} -> {saved} crops")
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print("done ->", dst)

if __name__ == "__main__":
    main()
