"""
Script to generate sample_data/ — run once to create placeholder images + annotations.csv.
Also called automatically by app.py on first launch if sample_data is empty.
"""

import os
import csv
import random
import numpy as np
from PIL import Image, ImageDraw

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_data")
IMAGES_DIR = os.path.join(SAMPLE_DIR, "images")
CSV_PATH   = os.path.join(SAMPLE_DIR, "annotations.csv")

CLASSES    = ["person", "car", "bicycle", "dog", "traffic_light"]
ANNOTATORS = ["alice", "bob", "carol"]
SPLITS     = ["train", "train", "train", "train", "train", "val", "val", "test"]

IMAGE_W, IMAGE_H = 640, 480
NUM_IMAGES = 10

random.seed(42)
np.random.seed(42)


def make_placeholder_image(image_id: str, seed: int) -> str:
    """Draw a simple scene and return the saved file path."""
    rng = np.random.default_rng(seed)
    bg = tuple(rng.integers(30, 160, 3).tolist())
    img = Image.new("RGB", (IMAGE_W, IMAGE_H), bg)
    draw = ImageDraw.Draw(img)

    for _ in range(rng.integers(2, 5)):
        color = tuple(rng.integers(80, 255, 3).tolist())
        x0 = int(rng.integers(0, IMAGE_W - 100))
        y0 = int(rng.integers(0, IMAGE_H - 80))
        x1 = x0 + int(rng.integers(60, 200))
        y1 = y0 + int(rng.integers(50, 150))
        shape = rng.integers(0, 3)
        if shape == 0:
            draw.rectangle([x0, y0, min(x1, IMAGE_W), min(y1, IMAGE_H)], fill=color)
        elif shape == 1:
            draw.ellipse([x0, y0, min(x1, IMAGE_W), min(y1, IMAGE_H)], fill=color)
        else:
            draw.polygon(
                [(x0, min(y1, IMAGE_H)), ((x0+x1)//2, y0), (min(x1, IMAGE_W), min(y1, IMAGE_H))],
                fill=color,
            )

    draw.text((8, 8), f"[{image_id}]", fill=(255, 255, 255))

    filename = f"{image_id}.jpg"
    path = os.path.join(IMAGES_DIR, filename)
    img.save(path, "JPEG", quality=85)
    return os.path.join("sample_data", "images", filename)


def generate():
    os.makedirs(IMAGES_DIR, exist_ok=True)

    rows = []

    for i in range(1, NUM_IMAGES + 1):
        image_id = f"img_{i:03d}"
        img_rel_path = make_placeholder_image(image_id, seed=i * 7)

        split = random.choice(SPLITS)
        annotator = random.choice(ANNOTATORS)
        label = random.choice(CLASSES)
        conf = round(random.uniform(0.55, 1.0), 3)
        bx = random.randint(30, 300)
        by = random.randint(30, 200)
        bw = random.randint(80, 250)
        bh = random.randint(60, 180)

        # Clean annotation
        rows.append({
            "image_id":   image_id,
            "image_path": img_rel_path,
            "label":      label,
            "bbox_x":     bx,
            "bbox_y":     by,
            "bbox_w":     bw,
            "bbox_h":     bh,
            "confidence": conf,
            "annotator":  annotator,
            "split":      split,
        })

    # --- Intentional quality issues ---

    # Missing label
    rows.append({
        "image_id": "img_011", "image_path": "sample_data/images/img_011.jpg",
        "label": "",  # ISSUE: empty label
        "bbox_x": 100, "bbox_y": 80, "bbox_w": 120, "bbox_h": 90,
        "confidence": 0.82, "annotator": "alice", "split": "train",
    })
    make_placeholder_image("img_011", seed=77)

    # Invalid bounding box (negative width)
    rows.append({
        "image_id": "img_002", "image_path": "sample_data/images/img_002.jpg",
        "label": "car",
        "bbox_x": 200, "bbox_y": 150, "bbox_w": -50, "bbox_h": -30,  # ISSUE: negative dims
        "confidence": 0.91, "annotator": "bob", "split": "train",
    })

    # Very small bounding box (area < 1% of image)
    rows.append({
        "image_id": "img_003", "image_path": "sample_data/images/img_003.jpg",
        "label": "bicycle",
        "bbox_x": 310, "bbox_y": 200, "bbox_w": 6, "bbox_h": 5,  # ISSUE: tiny 30px²
        "confidence": 0.75, "annotator": "carol", "split": "val",
    })

    # Low confidence annotation
    rows.append({
        "image_id": "img_004", "image_path": "sample_data/images/img_004.jpg",
        "label": "dog",
        "bbox_x": 50, "bbox_y": 60, "bbox_w": 110, "bbox_h": 90,
        "confidence": 0.38,  # ISSUE: below 0.60
        "annotator": "alice", "split": "train",
    })

    # Duplicate annotation (copy of img_001 row)
    first_row = rows[0].copy()
    rows.append(first_row)  # ISSUE: exact duplicate

    # Missing image path
    rows.append({
        "image_id": "img_012", "image_path": "",  # ISSUE: missing path
        "label": "person",
        "bbox_x": 140, "bbox_y": 100, "bbox_w": 130, "bbox_h": 160,
        "confidence": 0.88, "annotator": "bob", "split": "test",
    })

    # Conflicting labels — same image_id, different labels
    rows.append({
        "image_id": "img_005", "image_path": "sample_data/images/img_005.jpg",
        "label": "person",  # ISSUE: img_005 already has a label, adding a conflicting one
        "bbox_x": 200, "bbox_y": 100, "bbox_w": 90, "bbox_h": 110,
        "confidence": 0.79, "annotator": "carol", "split": "train",
    })
    rows.append({
        "image_id": "img_005", "image_path": "sample_data/images/img_005.jpg",
        "label": "car",  # Different label for same image
        "bbox_x": 300, "bbox_y": 150, "bbox_w": 100, "bbox_h": 80,
        "confidence": 0.81, "annotator": "alice", "split": "train",
    })

    # Class imbalance — add many more "person" entries
    for j in range(13, 18):
        image_id = f"img_{j:03d}"
        make_placeholder_image(image_id, seed=j * 13)
        rows.append({
            "image_id":   image_id,
            "image_path": f"sample_data/images/{image_id}.jpg",
            "label":      "person",  # ISSUE: over-represented class
            "bbox_x":     random.randint(20, 300),
            "bbox_y":     random.randint(20, 200),
            "bbox_w":     random.randint(80, 220),
            "bbox_h":     random.randint(60, 170),
            "confidence": round(random.uniform(0.65, 0.98), 3),
            "annotator":  random.choice(ANNOTATORS),
            "split":      random.choice(SPLITS),
        })

    fieldnames = [
        "image_id", "image_path", "label",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "confidence", "annotator", "split",
    ]
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} annotation rows → {CSV_PATH}")
    print(f"Placeholder images saved to {IMAGES_DIR}/")


if __name__ == "__main__":
    generate()
