"""
report_generator.py — Dataset readiness report generation.

Supports two modes:
  1. Rule-based (always available, no API key needed)
  2. LLM-enhanced (uses ANTHROPIC_API_KEY or OPENAI_API_KEY if present)
"""

import os
from datetime import datetime
from typing import Any

# --- Rule-based report -----------------------------------------------------------


def _readiness_label(score: float) -> str:
    if score >= 85:
        return "✅ Ready for Training"
    elif score >= 65:
        return "⚠️ Needs Minor Fixes"
    elif score >= 40:
        return "🔶 Significant Issues"
    else:
        return "❌ Not Ready"


def _top_risks(counts: dict, score: float) -> list[str]:
    risks = []
    if counts.get("missing_labels", 0) > 0:
        risks.append(f"**Missing labels** on {counts['missing_labels']} annotation(s) — will corrupt training signal.")
    if counts.get("invalid_bboxes", 0) > 0:
        risks.append(f"**Invalid bounding boxes** ({counts['invalid_bboxes']} rows) — detector will produce NaN losses.")
    if counts.get("missing_image_paths", 0) > 0:
        risks.append(f"**Missing image paths** ({counts['missing_image_paths']} rows) — training pipeline will crash.")
    if counts.get("low_confidence", 0) > 0:
        risks.append(f"**Low-confidence annotations** ({counts['low_confidence']} rows) — may introduce label noise.")
    if counts.get("duplicates", 0) > 0:
        risks.append(f"**Duplicate annotations** ({counts['duplicates']} rows) — risk of data leakage between splits.")
    if counts.get("conflicting_labels", 0) > 0:
        risks.append(f"**Conflicting labels** ({counts['conflicting_labels']} rows) — ambiguous ground truth.")
    imb = counts.get("class_imbalance_score", 0)
    if imb > 0.4:
        risks.append(f"**Class imbalance** (score {imb:.0%}) — minority classes may be under-learned.")
    if not risks:
        risks.append("No critical risks detected. Dataset appears clean.")
    return risks


def _recommended_fixes(counts: dict) -> list[str]:
    fixes = []
    if counts.get("missing_labels", 0) > 0:
        fixes.append("Fill in missing label fields or remove incomplete rows before export.")
    if counts.get("invalid_bboxes", 0) > 0:
        fixes.append("Correct invalid bounding boxes (width/height ≤ 0) in your annotation tool.")
    if counts.get("missing_image_paths", 0) > 0:
        fixes.append("Verify image file paths are correct and images are accessible.")
    if counts.get("low_confidence", 0) > 0:
        fixes.append("Schedule a re-review pass for annotations with confidence < 0.60.")
    if counts.get("tiny_bboxes", 0) > 0:
        fixes.append("Review tiny bounding boxes — consider a minimum size threshold policy.")
    if counts.get("duplicates", 0) > 0:
        fixes.append("Run de-duplication before finalizing train/val/test splits.")
    if counts.get("conflicting_labels", 0) > 0:
        fixes.append("Resolve multi-label conflicts with a consensus review or active learning pass.")
    if counts.get("class_imbalance_score", 0) > 0.4:
        fixes.append("Apply data augmentation or collect additional samples for minority classes.")
    if not fixes:
        fixes.append("Dataset looks clean — proceed to model training.")
    return fixes


def generate_rule_based_report(summary: dict[str, Any]) -> str:
    score = summary.get("score", 0)
    counts = summary.get("counts", {})
    n_total = summary.get("n_total", 0)
    n_images = summary.get("n_images", 0)
    n_classes = summary.get("n_classes", 0)
    label_dist = summary.get("label_distribution", {})
    split_dist = summary.get("split_distribution", {})
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M UTC")

    readiness = _readiness_label(score)
    risks = _top_risks(counts, score)
    fixes = _recommended_fixes(counts)

    label_lines = "\n".join(f"  - `{k}`: {v} annotations" for k, v in label_dist.items()) or "  - N/A"
    split_lines = "\n".join(f"  - `{k}`: {v} rows" for k, v in split_dist.items()) or "  - N/A"
    risk_lines  = "\n".join(f"- {r}" for r in risks)
    fix_lines   = "\n".join(f"- {f}" for f in fixes)

    next_steps = """
1. Address all **High** severity issues (missing labels, invalid boxes, missing paths).
2. Re-export the cleaned annotation CSV from your labeling tool.
3. Re-run VisionData QA to verify the quality score improved above 85.
4. Confirm train / val / test split ratios are appropriate (recommend 70/15/15 minimum).
5. Run a sanity-check training for 1–2 epochs before full training run.
6. Monitor loss curves for NaN or instability, which may indicate residual annotation errors.
""".strip()

    fde_notes = """
**Integration opportunity:** VisionData QA can be embedded as a pre-training gate in your
MLOps pipeline. Add it as a GitHub Actions step, a Prefect task, or a Kubeflow component that
blocks model training runs if the dataset score falls below a configurable threshold (e.g. 80).

**Customer onboarding use case:** During a new customer onboarding, a Forward Deployed Engineer
can run this tool on the customer's first exported dataset batch to immediately surface data
quality gaps — before any model training cost is incurred. This creates a consultative moment
that accelerates platform adoption and trust.

**Recommended integrations:** Encord Active → VisionData QA → training pipeline quality gate →
model registry with dataset provenance metadata attached to each model version.
""".strip()

    report = f"""# VisionData QA — Dataset Readiness Report

**Generated:** {generated_at}
**Status:** {readiness}
**Quality Score:** {score}/100

---

## 1. Dataset Summary

| Metric | Value |
|--------|-------|
| Total Annotations | {n_total} |
| Unique Images | {n_images} |
| Annotation Classes | {n_classes} |
| Quality Score | **{score}/100** |
| Readiness | **{readiness}** |

**Label distribution:**
{label_lines}

**Split distribution:**
{split_lines}

---

## 2. Main Risks

{risk_lines}

---

## 3. Recommended Fixes

{fix_lines}

---

## 4. Next Steps for ML & Data Teams

{next_steps}

---

## 5. Forward Deployed Engineer Notes

{fde_notes}

---

*Report generated by [VisionData QA](https://github.com) — AI Dataset Quality & Annotation Review Tool*
"""
    return report.strip()


# --- LLM-enhanced report --------------------------------------------------------


def generate_llm_report(summary: dict[str, Any]) -> str:
    """
    Attempt to generate an LLM-enhanced report.
    Falls back to rule-based report if no API key is available.
    """
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    openai_key    = os.getenv("OPENAI_API_KEY", "")

    if anthropic_key:
        return _anthropic_report(summary, anthropic_key)
    elif openai_key:
        return _openai_report(summary, openai_key)
    else:
        return generate_rule_based_report(summary)


def _build_prompt(summary: dict[str, Any]) -> str:
    score   = summary.get("score", 0)
    counts  = summary.get("counts", {})
    n_total = summary.get("n_total", 0)
    label_dist = summary.get("label_distribution", {})

    return f"""You are a Forward Deployed Engineer at an AI data infrastructure company.
Write a concise, executive-friendly dataset readiness report for an ML team.

Dataset stats:
- Total annotations: {n_total}
- Quality score: {score}/100
- Issue counts: {counts}
- Label distribution: {label_dist}

The report must include:
1. A one-sentence readiness verdict
2. Top 3 risks (specific, actionable)
3. Recommended fixes (numbered list)
4. Next steps for the ML team
5. A short "Forward Deployed Engineer Notes" section on how this fits into a customer workflow

Use markdown. Be specific and professional. Do not use filler language."""


def _anthropic_report(summary: dict[str, Any], api_key: str) -> str:
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1500,
            messages=[{"role": "user", "content": _build_prompt(summary)}],
        )
        llm_text = message.content[0].text
        header = f"# VisionData QA — Dataset Readiness Report *(AI-Enhanced)*\n\n"
        return header + llm_text
    except Exception as e:
        return generate_rule_based_report(summary) + f"\n\n*LLM generation failed: {e}*"


def _openai_report(summary: dict[str, Any], api_key: str) -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": _build_prompt(summary)}],
            max_tokens=1500,
        )
        llm_text = resp.choices[0].message.content
        header = "# VisionData QA — Dataset Readiness Report *(AI-Enhanced)*\n\n"
        return header + llm_text
    except Exception as e:
        return generate_rule_based_report(summary) + f"\n\n*LLM generation failed: {e}*"
