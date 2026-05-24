"""
quality_checks.py — Annotation validation engine for VisionData QA.

Detects common annotation quality issues in computer vision datasets
and produces a 0–100 dataset readiness score.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any

REQUIRED_COLUMNS = [
    "image_id", "image_path", "label", "bbox_x", "bbox_y",
    "bbox_w", "bbox_h", "confidence", "annotator", "split"
]

# Penalty weights for scoring (sum to ~100 points max deduction)
PENALTIES = {
    "missing_labels":       {"weight": 20, "severity": "High"},
    "invalid_bboxes":       {"weight": 20, "severity": "High"},
    "missing_image_paths":  {"weight": 15, "severity": "High"},
    "low_confidence":       {"weight": 15, "severity": "Medium"},
    "tiny_bboxes":          {"weight": 10, "severity": "Medium"},
    "duplicates":           {"weight": 10, "severity": "Medium"},
    "class_imbalance":      {"weight": 10, "severity": "Medium"},
    "conflicting_labels":   {"weight": 10, "severity": "Medium"},
}

TINY_BBOX_THRESHOLD = 0.01   # 1% of assumed 640x640 image area
IMAGE_AREA_ASSUMPTION = 640 * 640
CONFIDENCE_THRESHOLD = 0.60


def check_missing_required_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def check_missing_labels(df: pd.DataFrame) -> pd.Series:
    return df["label"].isna() | (df["label"].astype(str).str.strip() == "")


def check_missing_image_paths(df: pd.DataFrame) -> pd.Series:
    return df["image_path"].isna() | (df["image_path"].astype(str).str.strip() == "")


def check_duplicate_annotations(df: pd.DataFrame) -> pd.Series:
    key_cols = ["image_id", "label", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    existing = [c for c in key_cols if c in df.columns]
    return df.duplicated(subset=existing, keep=False)


def check_invalid_bboxes(df: pd.DataFrame) -> pd.Series:
    w_invalid = pd.to_numeric(df["bbox_w"], errors="coerce").fillna(-1) <= 0
    h_invalid = pd.to_numeric(df["bbox_h"], errors="coerce").fillna(-1) <= 0
    return w_invalid | h_invalid


def check_tiny_bboxes(df: pd.DataFrame) -> pd.Series:
    w = pd.to_numeric(df["bbox_w"], errors="coerce").fillna(0)
    h = pd.to_numeric(df["bbox_h"], errors="coerce").fillna(0)
    area = w * h
    return (area > 0) & (area < TINY_BBOX_THRESHOLD * IMAGE_AREA_ASSUMPTION)


def check_low_confidence(df: pd.DataFrame) -> pd.Series:
    conf = pd.to_numeric(df["confidence"], errors="coerce").fillna(1.0)
    return conf < CONFIDENCE_THRESHOLD


def check_conflicting_labels(df: pd.DataFrame) -> pd.Series:
    """Flag rows where the same image_id has more than one distinct label."""
    label_counts = df.groupby("image_id")["label"].nunique()
    conflicted_ids = label_counts[label_counts > 1].index
    return df["image_id"].isin(conflicted_ids)


def compute_class_imbalance_score(df: pd.DataFrame) -> float:
    """
    Returns 0.0 (balanced) to 1.0 (severely imbalanced).
    Uses ratio of max to min class frequency.
    """
    counts = df["label"].dropna().value_counts()
    if len(counts) < 2:
        return 0.0
    ratio = counts.max() / (counts.min() + 1e-9)
    # Normalize: ratio of 1 = 0, ratio of 10+ = 1
    return min(1.0, (ratio - 1) / 9.0)


def run_all_checks(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run all quality checks and return a comprehensive results dict.
    """
    missing_cols = check_missing_required_columns(df)
    if missing_cols:
        return {
            "error": f"Missing required columns: {missing_cols}",
            "missing_columns": missing_cols,
        }

    n = len(df)

    flags = pd.DataFrame(index=df.index)
    flags["missing_label"]      = check_missing_labels(df)
    flags["missing_image_path"] = check_missing_image_paths(df)
    flags["duplicate"]          = check_duplicate_annotations(df)
    flags["invalid_bbox"]       = check_invalid_bboxes(df)
    flags["tiny_bbox"]          = check_tiny_bboxes(df)
    flags["low_confidence"]     = check_low_confidence(df)
    flags["conflicting_label"]  = check_conflicting_labels(df)

    counts = {
        "missing_labels":      int(flags["missing_label"].sum()),
        "missing_image_paths": int(flags["missing_image_path"].sum()),
        "duplicates":          int(flags["duplicate"].sum()),
        "invalid_bboxes":      int(flags["invalid_bbox"].sum()),
        "tiny_bboxes":         int(flags["tiny_bbox"].sum()),
        "low_confidence":      int(flags["low_confidence"].sum()),
        "conflicting_labels":  int(flags["conflicting_label"].sum()),
    }

    imbalance_score = compute_class_imbalance_score(df)
    counts["class_imbalance_score"] = round(imbalance_score, 3)

    # --- Scoring ---
    score = 100.0

    def _deduct(key, penalty_key, count, total):
        if total == 0:
            return 0
        rate = count / total
        return PENALTIES[penalty_key]["weight"] * min(rate * 3, 1.0)

    score -= _deduct("missing_labels",      "missing_labels",      counts["missing_labels"],      n)
    score -= _deduct("invalid_bboxes",      "invalid_bboxes",      counts["invalid_bboxes"],      n)
    score -= _deduct("missing_image_paths", "missing_image_paths", counts["missing_image_paths"], n)
    score -= _deduct("low_confidence",      "low_confidence",      counts["low_confidence"],      n)
    score -= _deduct("tiny_bboxes",         "tiny_bboxes",         counts["tiny_bboxes"],         n)
    score -= _deduct("duplicates",          "duplicates",          counts["duplicates"],           n)
    score -= _deduct("conflicting_labels",  "conflicting_labels",  counts["conflicting_labels"],  n)
    score -= PENALTIES["class_imbalance"]["weight"] * imbalance_score

    score = max(0.0, round(score, 1))

    # --- Issue summary table ---
    issue_rows = [
        {
            "Issue Type":       "Missing Labels",
            "Count":            counts["missing_labels"],
            "Rate":             f"{counts['missing_labels']/n:.1%}",
            "Severity":         PENALTIES["missing_labels"]["severity"],
            "Recommendation":   "Fill in or remove rows with empty label fields.",
        },
        {
            "Issue Type":       "Invalid Bounding Boxes",
            "Count":            counts["invalid_bboxes"],
            "Rate":             f"{counts['invalid_bboxes']/n:.1%}",
            "Severity":         PENALTIES["invalid_bboxes"]["severity"],
            "Recommendation":   "Correct or discard annotations with width/height ≤ 0.",
        },
        {
            "Issue Type":       "Missing Image Paths",
            "Count":            counts["missing_image_paths"],
            "Rate":             f"{counts['missing_image_paths']/n:.1%}",
            "Severity":         PENALTIES["missing_image_paths"]["severity"],
            "Recommendation":   "Ensure all rows reference a valid image file path.",
        },
        {
            "Issue Type":       "Low Confidence (<0.60)",
            "Count":            counts["low_confidence"],
            "Rate":             f"{counts['low_confidence']/n:.1%}",
            "Severity":         PENALTIES["low_confidence"]["severity"],
            "Recommendation":   "Re-review or discard low-confidence annotations before training.",
        },
        {
            "Issue Type":       "Tiny Bounding Boxes",
            "Count":            counts["tiny_bboxes"],
            "Rate":             f"{counts['tiny_bboxes']/n:.1%}",
            "Severity":         PENALTIES["tiny_bboxes"]["severity"],
            "Recommendation":   "Verify tiny boxes are intentional; they may be noise.",
        },
        {
            "Issue Type":       "Duplicate Annotations",
            "Count":            counts["duplicates"],
            "Rate":             f"{counts['duplicates']/n:.1%}",
            "Severity":         PENALTIES["duplicates"]["severity"],
            "Recommendation":   "De-duplicate before training to avoid label leakage.",
        },
        {
            "Issue Type":       "Conflicting Labels",
            "Count":            counts["conflicting_labels"],
            "Rate":             f"{counts['conflicting_labels']/n:.1%}",
            "Severity":         PENALTIES["conflicting_labels"]["severity"],
            "Recommendation":   "Resolve images assigned to multiple label classes.",
        },
        {
            "Issue Type":       "Class Imbalance",
            "Count":            "—",
            "Rate":             f"{imbalance_score:.0%} imbalance",
            "Severity":         PENALTIES["class_imbalance"]["severity"],
            "Recommendation":   "Use oversampling, augmentation, or collect more data for minority classes.",
        },
    ]
    issue_summary = pd.DataFrame(issue_rows)

    # Annotated dataframe with row-level flags
    flagged_df = df.copy()
    flagged_df["⚠ missing_label"]      = flags["missing_label"]
    flagged_df["⚠ missing_image_path"] = flags["missing_image_path"]
    flagged_df["⚠ duplicate"]          = flags["duplicate"]
    flagged_df["⚠ invalid_bbox"]       = flags["invalid_bbox"]
    flagged_df["⚠ tiny_bbox"]          = flags["tiny_bbox"]
    flagged_df["⚠ low_confidence"]     = flags["low_confidence"]
    flagged_df["⚠ conflicting_label"]  = flags["conflicting_label"]
    flagged_df["has_issue"]            = flags.any(axis=1)

    return {
        "score":         score,
        "counts":        counts,
        "issue_summary": issue_summary,
        "flagged_df":    flagged_df,
        "flags":         flags,
        "n_total":       n,
        "n_images":      df["image_id"].nunique(),
        "n_classes":     df["label"].dropna().nunique(),
        "missing_cols":  [],
    }
