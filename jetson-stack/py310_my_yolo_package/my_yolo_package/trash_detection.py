"""Gemini litter detection helpers, independent of ROS and OpenCV.

The detector returns boxes in the coordinate system of the *submitted* frame.
A caller must retain that frame and must never apply a delayed result blindly to
another image. Networking is intentionally isolated from ROS callbacks.
"""
from dataclasses import dataclass
import io
import math
import os
import time
from typing import Optional, Tuple


@dataclass(frozen=True)
class Candidate:
    label: str
    confidence: str
    box: Tuple[int, int, int, int]  # x_min, y_min, x_max, y_max


@dataclass(frozen=True)
class DetectionResult:
    candidates: Tuple[Candidate, ...]
    elapsed_seconds: float


class DetectionError(RuntimeError):
    """The request failed or returned an invalid response (not 'no trash')."""


def normalized_box_to_pixels(box, width, height):
    """Convert Gemini's [ymin,xmin,ymax,xmax] 0..1000 box to pixels."""
    if width <= 0 or height <= 0 or len(box) != 4:
        raise ValueError("Invalid image dimensions or bounding box")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or v > 1000 for v in box):
        raise ValueError("Bounding-box coordinates must be finite values in 0..1000")
    # Gemini returns y before x, while downstream OpenCV boxes use x before y.
    y0, x0, y1, x1 = box
    result = (int(x0 * width / 1000), int(y0 * height / 1000),
              int(x1 * width / 1000), int(y1 * height / 1000))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError("Bounding box must have positive pixel area")
    return result


def select_candidate(candidates, width, height, policy="depth", distances=None):
    """Select a target; closest-depth mode never guesses when depth is missing.

    distances maps candidate indices to distance in metres. Callers must
    establish that depth is aligned, fresh and calibrated before using it.
    """
    if policy not in ("center", "depth"):
        raise ValueError("policy must be center or depth")
    ranked = []
    for i, candidate in enumerate(candidates):
        x0, y0, x1, y1 = candidate.box
        center_distance = ((x0 + x1) / 2 - width / 2) ** 2 + ((y0 + y1) / 2 - height / 2) ** 2
        if policy == "depth":
            value = (distances or {}).get(i)
            if value is None or not math.isfinite(value) or value <= 0:
                continue
            key = (value, center_distance)
        else:
            key = (center_distance,)
        ranked.append((key, i, candidate))
    return min(ranked, default=(None, None, None))[2]


class GeminiDetector:
    """One blocking request; call from a worker, never from a ROS callback."""

    def __init__(self, model="gemini-3.8-flash", timeout_ms=15000):
        # Optional dependencies are imported only when the detector is enabled.
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field
        from typing import Literal, List

        class Detection(BaseModel):
            label: Literal["bottle", "can", "cup", "wrapper", "bag", "paper", "cigarette", "food", "other"]
            confidence: Literal["high", "medium", "low"]
            box_2d: List[int] = Field(min_length=4, max_length=4)

        class Result(BaseModel):
            has_trash: bool
            detections: List[Detection]

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise DetectionError("GEMINI_API_KEY is not set")
        self.types, self.Result, self.model = types, Result, model
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))

    def detect(self, rgb_image):
        """Detect on a PIL RGB image. Raises DetectionError on request failure."""
        image = rgb_image.convert("RGB")
        # Save the original size before resizing; returned coordinates must map
        # back to the exact camera frame submitted by the caller.
        width, height = image.size
        image.thumbnail((1536, 1536))
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=85)
        prompt = ("Find litter on the ground. Return no detections when none is visible. "
                  "Exclude leaves, shadows, bins and objects being used. "
                  "Box format: [y_min,x_min,y_max,x_max] normalized 0-1000.")
        config = self.types.GenerateContentConfig(
            thinking_config=self.types.ThinkingConfig(thinking_level=self.types.ThinkingLevel.LOW),
            response_mime_type="application/json", response_schema=self.Result)
        start = time.monotonic()
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=[self.types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), prompt],
                config=config)
            result = response.parsed
            if result is None:
                raise DetectionError("Gemini returned an unparseable response")
            # An API error or contradictory response is not a valid empty scene.
            if result.has_trash and not result.detections:
                raise DetectionError("Gemini reported trash without a bounding box")
            if not result.has_trash and result.detections:
                raise DetectionError("Gemini returned conflicting trash and detection fields")
            candidates = []
            for d in result.detections:
                try:
                    box = normalized_box_to_pixels(d.box_2d, width, height)
                except ValueError:
                    continue
                candidates.append(Candidate(d.label, d.confidence, box))
            if result.has_trash and not candidates:
                raise DetectionError("Gemini returned no valid bounding boxes")
            return DetectionResult(tuple(candidates), time.monotonic() - start)
        except DetectionError:
            raise
        except Exception as exc:
            raise DetectionError("Gemini request failed: " + str(exc)) from exc


class YoloFallbackDetector:
    """Optional YOLO adapter; load only when fallback is explicitly enabled.

    The eventual launch integration must pass the model path, threshold and
    class IDs appropriate to the deployed robot. This adapter does not bypass
    depth selection, tracker checks or pre-pick verification.
    """

    def __init__(self, model_path, confidence=0.4, classes=None, device="cuda"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.classes = classes
        self.device = device

    def detect(self, rgb_image):
        import numpy as np
        start = time.monotonic()
        # Ultralytics expects an OpenCV-style BGR array for numpy inputs.
        image = np.asarray(rgb_image.convert("RGB"))[:, :, ::-1].copy()
        height, width = image.shape[:2]
        results = self.model(source=image, device=self.device, conf=self.confidence,
                             classes=self.classes, verbose=False)
        candidates = []
        for item in results[0].boxes:
            x0, y0, x1, y1 = map(float, item.xyxy[0])
            box = (max(0, min(width, int(x0))), max(0, min(height, int(y0))),
                   max(0, min(width, int(x1))), max(0, min(height, int(y1))))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            class_id = int(item.cls[0])
            candidates.append(Candidate(str(self.model.names[class_id]), "yolo", box))
        return DetectionResult(tuple(candidates), time.monotonic() - start)
