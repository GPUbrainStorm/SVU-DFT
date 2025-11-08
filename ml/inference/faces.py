from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import insightface

# face detection and alignment using InsightFace library
class FaceAligner:
    def __init__(
        self,
        target_size: int = 224,
        *,
        providers: list[str] | None = None, 
        det_size: tuple[int, int] = (640, 640),
        ctx_id: int = 0,
        margin: int = 0,
    ):
        # size of output face crop
        self.target = target_size 
        # extra padding around detected face
        self.margin = max(0, margin) 
        # use CPU if no providers specified
        providers = providers or ["CPUExecutionProvider"] 
        # initialize face detection model
        self.app = insightface.app.FaceAnalysis(providers=providers) 
        # load model weights and prepare for inference
        self.app.prepare(ctx_id=ctx_id, det_size=det_size) 

    @staticmethod
    def _similarity_transform(src, dst):
        # calculate transformation matrix to align face landmarks
        # this handles rotation, scaling, and translation
        src = np.array(src).astype(np.float32)
        dst = np.array(dst).astype(np.float32)
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        return M

    # align a single detected face to standard position
    def align_one(self, frame_bgr, kps):
        # standard face landmark positions (eyes, nose, mouth)
        ref = np.array([
            # 5 key points: left eye, right eye, nose, left mouth, right mouth
            [ 38.2946, 51.6963],
            [ 73.5318, 51.5014],
            [ 56.0252, 71.7366],
            [ 41.5493, 92.3655],
            [ 70.7299, 92.2041],
        ], dtype=np.float32)
        # calculate available space after margin
        inner = self.target - 2 * self.margin
        if inner <= 0:
            raise ValueError(f"Margin {self.margin} too large for target {self.target}")
        # scale reference points to match target size
        scale = inner / 112.0
        ref *= scale
        # apply margin offset
        if self.margin:
            ref += self.margin
        # compute alignment transformation
        M = self._similarity_transform(kps, ref)
        # apply transformation to get aligned face crop
        aligned = cv2.warpAffine(frame_bgr, M, (self.target, self.target), flags=cv2.INTER_LINEAR)
        return aligned

    # find all faces in frame and return aligned crops
    def detect_and_align(self, frame_bgr):
        # detect all faces in the image
        faces = self.app.get(frame_bgr)
        crops = []
        # align each detected face
        for f in faces:
            kps = f.kps.astype(np.float32) 
            crop = self.align_one(frame_bgr, kps)
            # package face info with aligned crop
            crops.append({"bbox": f.bbox.tolist(), "kps": kps.tolist(), "crop": crop})
        return crops