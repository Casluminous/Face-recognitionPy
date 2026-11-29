"""FaceDetectorService (SSD detect + genderage gender) — port of Java version.

Gender comes from InsightFace's ``genderage.onnx`` (96x96, outputs
``[female_logit, male_logit, age/100]``). The 2015 Caffe gender net was
dropped: it labelled a clear female portrait "Male 100%" and its 227x227
aligned crop geometry is no longer needed.
"""
from __future__ import annotations

import logging
import math
import threading

import cv2
import numpy as np

from ..config import AppConfig
from .gender import classify_genderage

log = logging.getLogger(__name__)

# InsightFace crops genderage candidates as max(w, h) * 1.5 around the box.
GENDER_CROP_SCALE = 1.5


def gender_crop(image: np.ndarray, rect, size: int) -> np.ndarray | None:
    """Square face crop matching InsightFace's ``face_align.transform``.

    The model expects the face box centred in a window whose side is
    ``max(w, h) * 1.5``, resized to ``size``. Feeding it the tighter 1.3x
    square crop used for SSD/gender before would cut the forehead and chin.
    """
    if image is None or image.size == 0:
        return None
    H, W = image.shape[:2]
    x, y, w, h = (float(v) for v in rect)
    if w <= 0 or h <= 0 or W <= 0 or H <= 0:
        return None
    side = max(w, h) * GENDER_CROP_SCALE
    if side <= 0:
        return None
    scale = float(size) / side
    cx, cy = x + w / 2.0, y + h / 2.0
    matrix = np.array([[scale, 0.0, size / 2.0 - cx * scale],
                       [0.0, scale, size / 2.0 - cy * scale]], dtype=np.float32)
    crop = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return crop if crop.size else None



def square_crop(image: np.ndarray, rect, pad: float = 0.30) -> np.ndarray | None:
    """Crop a padded square around ``rect``.

    The gender net always receives a square blob; cropping a square first
    keeps the face proportions intact instead of stretching a tall box.
    """
    H, W = image.shape[:2]
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None
    side = round(max(w, h) * (1.0 + pad))
    side = max(1, min(side, W, H))
    cx, cy = x + w / 2.0, y + h / 2.0
    x1 = min(max(0, round(cx - side / 2.0)), W - side)
    y1 = min(max(0, round(cy - side / 2.0)), H - side)
    crop = image[y1:y1 + side, x1:x1 + side]
    return crop.copy() if crop.size else None


def crop_quality_ok(face: np.ndarray, size: int, min_sharpness: float,
                    min_brightness: float, max_brightness: float) -> bool:
    """Reject crops the gender net would only hallucinate on.

    Blur, near-dark and blown-out frames are exactly what makes the Caffe
    gender model answer "Male" with high confidence on a fresh camera.
    Sharpness is measured on the network-sized crop so the threshold does
    not depend on the face size in the frame.
    """
    if face is None or face.size == 0:
        return False
    gray = face if face.ndim == 2 else cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return False
    mean = float(np.mean(gray))
    if not (min_brightness <= mean <= max_brightness):
        return False
    if gray.shape[1] != size or gray.shape[0] != size:
        interp = cv2.INTER_AREA if gray.shape[0] > size else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (size, size), interpolation=interp)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return math.isfinite(variance) and variance >= min_sharpness


class FaceDetectorService:
    def __init__(self, ssd_model: str, ssd_config: str, gender_model: str,
                 cfg: AppConfig | None = None, confidence: float = 0.35):
        self.cfg = cfg or AppConfig.get_instance()
        self._conf = float(confidence)
        self._lock = threading.Lock()
        self.face_net = cv2.dnn.readNetFromCaffe(ssd_config, ssd_model)
        self.gender_net = None
        self._gender_ok = False
        try:
            self.gender_net = cv2.dnn.readNetFromONNX(str(gender_model))
            self._gender_ok = not self.gender_net.empty()
        except (cv2.error, OSError, ValueError) as e:
            log.warning("Gender net unavailable: %s", e)
            self.gender_net = None
        fm = self.cfg.parse_double_array("detection.face.mean", [104.0, 177.0, 123.0])
        self.face_mean = tuple(fm[:3])
        self.face_size = self.cfg.face_input_size
        # genderage.onnx normalizes inside the graph (Sub/Mul head), so the
        # blob is fed raw — mean 0, scale 1 — exactly like insightface does.
        self.gender_mean = self.cfg.gender_input_mean
        self.gender_std = self.cfg.gender_input_std
        self.gender_size = self.cfg.gender_input_size
        self.gender_min_conf = self.cfg.gender_min_confidence
        self.gender_min_face_px = self.cfg.gender_min_face_px
        self.gender_min_sharpness = self.cfg.gender_min_sharpness
        self.gender_min_brightness = self.cfg.gender_min_brightness
        self.gender_max_brightness = self.cfg.gender_max_brightness

    @property
    def gender_available(self) -> bool: return self._gender_ok

    def _gender_logits(self, face: np.ndarray) -> np.ndarray | None:
        """Run genderage.onnx on a 96x96 crop; return ``[female, male, age]``."""
        blob = cv2.dnn.blobFromImage(face, 1.0 / self.gender_std,
                                     (self.gender_size, self.gender_size),
                                     (self.gender_mean,) * 3, swapRB=True, crop=False)
        with self._lock:
            self.gender_net.setInput(blob)
            preds = self.gender_net.forward()
        vector = np.asarray(preds, dtype=np.float32).reshape(-1)
        if vector.size < 2 or not np.all(np.isfinite(vector[:2])):
            log.debug("unexpected genderage output: %s", vector.shape)
            return None
        return vector

    def predict_gender(self, image: np.ndarray, rect,
                       landmarks=None) -> tuple[str, str] | None:
        """Predict gender for one face.

        Returns ``None`` when the crop is too small/blurry/dark to judge.
        ``None`` means "do not vote" — callers keep the previous cached
        label instead of displaying a fresh, unreliable guess.

        ``landmarks`` is accepted for API compatibility with the pipeline but
        is no longer used: InsightFace's genderage model is trained on plain
        centred square crops, not landmark-aligned ones.
        """
        if not self._gender_ok or image is None or image.size == 0:
            return None
        _, _, w, h = (float(v) for v in rect)
        if w <= 0 or h <= 0 or min(w, h) < self.gender_min_face_px:
            return None
        face = None
        try:
            face = gender_crop(image, rect, self.gender_size)
        except (cv2.error, ValueError, TypeError) as e:
            log.debug("gender crop failed: %s", e)
            face = None
        if face is None or face.size == 0:
            return None
        if not crop_quality_ok(face, self.gender_size, self.gender_min_sharpness,
                               self.gender_min_brightness, self.gender_max_brightness):
            log.debug("gender crop rejected (blur/brightness/size)")
            return None
        logits = self._gender_logits(face)
        if logits is None:
            return None
        return classify_genderage(logits, self.gender_min_conf)


    def detect_faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        H, W = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1.0, (self.face_size, self.face_size),
                                     self.face_mean, swapRB=False, crop=False)
        with self._lock:
            self.face_net.setInput(blob)
            dets = self.face_net.forward()
        out = []
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf <= self._conf:
                continue
            l, t, r, b = (float(dets[0, 0, i, k]) for k in range(3, 7))
            x1, y1 = max(0, int(l * W)), max(0, int(t * H))
            x2, y2 = min(W - 1, int(r * W)), min(H - 1, int(b * H))
            if x2 > x1 and y2 > y1:
                out.append((x1, y1, x2 - x1, y2 - y1))
        return out

    def detect_and_draw(self, image: np.ndarray) -> int:
        rects = self.detect_faces(image)
        for (x, y, w, h) in rects:
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            res = self.predict_gender(image, (x, y, w, h))
            if res is not None:
                label, pct = res
                cv2.putText(image, f"{label} {pct}".strip(), (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return len(rects)

    def close(self) -> None:
        pass
