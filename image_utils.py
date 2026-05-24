"""
image_utils.py — Image loading and bounding box rendering utilities.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io

# Color palette for bounding boxes (RGB)
BBOX_COLORS = {
    "normal":      (34, 197, 94),    # green
    "low_conf":    (234, 179, 8),    # yellow
    "invalid":     (239, 68, 68),    # red
    "tiny":        (249, 115, 22),   # orange
    "conflicting": (168, 85, 247),   # purple
}


def generate_placeholder_image(
    image_id: str,
    width: int = 640,
    height: int = 480,
    color_seed: int | None = None,
) -> Image.Image:
    """Generate a colored placeholder image with a label."""
    rng = np.random.default_rng(color_seed if color_seed is not None else abs(hash(image_id)) % 2**32)

    bg_color = tuple(rng.integers(40, 180, size=3).tolist())
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Draw 2–4 random shapes to simulate scene content
    n_shapes = rng.integers(2, 5)
    for _ in range(n_shapes):
        shape_color = tuple(rng.integers(100, 255, size=3).tolist())
        x0, y0 = rng.integers(0, width // 2), rng.integers(0, height // 2)
        x1, y1 = x0 + rng.integers(60, 200), y0 + rng.integers(60, 150)
        x1, y1 = min(x1, width), min(y1, height)
        kind = rng.integers(0, 3)
        if kind == 0:
            draw.rectangle([x0, y0, x1, y1], fill=shape_color)
        elif kind == 1:
            draw.ellipse([x0, y0, x1, y1], fill=shape_color)
        else:
            pts = [(x0, y1), ((x0 + x1) // 2, y0), (x1, y1)]
            draw.polygon(pts, fill=shape_color)

    # Watermark with image_id
    draw.text((10, 10), f"[{image_id}]", fill=(255, 255, 255))
    return img


def load_image(image_path: str, fallback_id: str = "unknown") -> tuple[Image.Image, bool]:
    """
    Load image from path. Returns (image, is_real).
    Falls back to a generated placeholder if the file doesn't exist.
    """
    if image_path and os.path.exists(image_path):
        try:
            img = Image.open(image_path).convert("RGB")
            return img, True
        except Exception:
            pass
    img = generate_placeholder_image(fallback_id)
    return img, False


def draw_bboxes(
    img: Image.Image,
    annotations: list[dict],
) -> Image.Image:
    """
    Draw bounding boxes on the image.

    Each annotation dict should have:
      bbox_x, bbox_y, bbox_w, bbox_h, label, confidence,
      flags: dict of {flag_name: bool}
    """
    img = img.copy()
    draw = ImageDraw.Draw(img)

    for ann in annotations:
        x = ann.get("bbox_x", 0)
        y = ann.get("bbox_y", 0)
        w = ann.get("bbox_w", 0)
        h = ann.get("bbox_h", 0)
        label = ann.get("label", "?")
        conf = ann.get("confidence", 1.0)
        flags = ann.get("flags", {})

        # Pick color based on worst issue
        if flags.get("invalid_bbox"):
            color = BBOX_COLORS["invalid"]
        elif flags.get("conflicting_label"):
            color = BBOX_COLORS["conflicting"]
        elif flags.get("tiny_bbox"):
            color = BBOX_COLORS["tiny"]
        elif flags.get("low_confidence"):
            color = BBOX_COLORS["low_conf"]
        else:
            color = BBOX_COLORS["normal"]

        try:
            x, y, w, h = float(x), float(y), float(w), float(h)
        except (ValueError, TypeError):
            continue

        if w <= 0 or h <= 0:
            # Draw an X marker at the nominal position
            cx, cy = int(x), int(y)
            draw.line([(cx - 10, cy - 10), (cx + 10, cy + 10)], fill=BBOX_COLORS["invalid"], width=3)
            draw.line([(cx + 10, cy - 10), (cx - 10, cy + 10)], fill=BBOX_COLORS["invalid"], width=3)
            continue

        x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

        # Label tag
        tag = f"{label} ({conf:.2f})" if conf else str(label)
        text_x, text_y = x0, max(0, y0 - 18)
        # Background pill
        draw.rectangle([text_x - 2, text_y, text_x + len(tag) * 7 + 4, text_y + 16], fill=color)
        draw.text((text_x + 2, text_y + 1), tag, fill=(255, 255, 255))

    return img


def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
