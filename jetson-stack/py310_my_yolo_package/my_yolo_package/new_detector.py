"""Detect street litter in one image with Gemini 3.8 Flash and draw the boxes.

    python test_detection.py photo.jpg      -> photo_detected.jpg
"""
import io
import os
import sys
import time
from typing import Literal

from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field

MODEL = "gemini-3.8-flash"
THINKING = "low"        # 3.8 Flash supports low / medium / high
MAX_SIDE = 1536         # downscale before upload; the model only sees ~1120 tokens of image anyway

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

Label = Literal["bottle", "can", "cup", "wrapper", "bag", "paper", "cigarette", "food", "other"]


class Detection(BaseModel):
    label: Label
    confidence: Literal["high", "medium", "low"]
    box_2d: list[int] = Field(min_length=4, max_length=4)  # [y_min, x_min, y_max, x_max], 0-1000


class Result(BaseModel):
    has_trash: bool                 # decided first, so "nothing here" is a real answer
    detections: list[Detection]


PROMPT = (
    "You are inspecting a street photo for litter: trash or waste lying on the ground or caught in "
    "the environment. Many images contain NO litter; then return has_trash=false and an empty list. "
    "Never invent items. Do NOT mark trash bins (unless litter is spilled around them), leaves, "
    "branches, dirt, puddles, shadows, road markings, drain covers, signs, or objects people are "
    "carrying or using. Confidence: 'high' = clearly litter, 'medium' = probably, 'low' = ambiguous. "
    "Box format: [y_min, x_min, y_max, x_max] normalized to 0-1000."
)

CONFIG = types.GenerateContentConfig(
    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[THINKING.upper()]),
    response_mime_type="application/json",
    response_schema=Result,
)


def load_image(path):
    return ImageOps.exif_transpose(Image.open(path))  # apply the phone rotation flag


def detect_trash(image_path):
    """Returns a list of {"label", "confidence", "box_2d": [x_min, y_min, x_max, y_max]} in pixels."""
    img = load_image(image_path)
    width, height = img.size
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=85)

    t0 = time.perf_counter()
    response = client.models.generate_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), PROMPT],
        config=CONFIG,
    )
    u = response.usage_metadata
    print(f"{MODEL}: {time.perf_counter() - t0:.2f}s | tokens in={u.prompt_token_count} "
          f"thoughts={u.thoughts_token_count or 0} out={u.candidates_token_count}")

    result = response.parsed
    if result is None:
        print("Unparseable response:", response.text)
        return []
    if not result.has_trash:
        return []

    detections = []
    for d in result.detections:
        y0, x0, y1, x1 = d.box_2d
        detections.append({
            "label": d.label,
            "confidence": d.confidence,
            "box_2d": [x0 * width // 1000, y0 * height // 1000, x1 * width // 1000, y1 * height // 1000],
        })
    return detections


def visualize(image_path, detections, output_path):
    img = load_image(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    scale = min(img.size)
    try:
        font = ImageFont.load_default(size=max(14, scale // 45))
    except TypeError:                       # Pillow < 10.1
        font = ImageFont.load_default()

    for d in detections:
        x0, y0, x1, y1 = d["box_2d"]
        color = "orange" if d["confidence"] == "low" else "red"
        text = f"{d['label']} ({d['confidence']})"
        tw, th = draw.textbbox((0, 0), text, font=font)[2:]
        ly = y0 - th - 4 if y0 - th - 4 >= 0 else y0
        draw.rectangle([x0, y0, x1, y1], outline=color, width=max(2, scale // 300))
        draw.rectangle([x0, ly, x0 + tw + 6, ly + th + 4], fill=color)
        draw.text((x0 + 3, ly + 2), text, fill="white", font=font)

    img.save(output_path, quality=90)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    image_file = sys.argv[1] if len(sys.argv) > 1 else "t1.jpg"
    boxes = detect_trash(image_file)
    if not boxes:
        print("No litter detected")
    else:
        for b in boxes:
            print(f"- {b['label']} ({b['confidence']}): {b['box_2d']}")
        visualize(image_file, boxes, image_file.rsplit(".", 1)[0] + "_detected.jpg")