# 🔍 VisionData QA

> **A lightweight Encord-style dataset quality layer for reviewing computer vision annotations before model training.**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/streamlit-1.35%2B-red)](https://streamlit.io)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Why I Built This

AI teams waste significant time and money training models on dirty datasets — only to discover annotation errors after the training run. Forward Deployed Engineers at companies like Encord routinely unblock customer onboardings by quickly surfacing dataset quality issues early in the workflow.

VisionData QA is a demo-quality prototype that shows how a dataset quality inspection layer can be operationalized in a day — giving ML and data teams a shared, exportable view of annotation health before a single GPU-hour is spent.

---

## Features

| Feature | Description |
|---|---|
| **Annotation Validation** | Detects missing labels, invalid bboxes, duplicates, low-confidence annotations, conflicting labels, tiny boxes |
| **Quality Score (0–100)** | Weighted penalty model gives an at-a-glance readiness number |
| **Interactive Dashboard** | 5-tab Streamlit UI: Overview, Issues, Annotation Explorer, Insights, Report |
| **Annotation Explorer** | Click any image to preview bounding boxes with color-coded issue highlighting |
| **Dataset Insights** | Class distribution, confidence histograms, annotator coverage, split balance charts |
| **Readiness Report** | Executive-friendly Markdown report — LLM-enhanced if API key present, rule-based fallback otherwise |
| **Sample Dataset** | Ships with synthetic images + annotated CSV including intentional quality issues |
| **Zero required API keys** | Fully functional without any paid service |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Frontend (app.py)           │
│                                                          │
│  ┌──────────┐ ┌────────────┐ ┌──────────┐ ┌─────────┐  │
│  │ Overview │ │Quality     │ │Annotation│ │Readiness│  │
│  │ Tab      │ │Issues Tab  │ │Explorer  │ │Report   │  │
│  └──────────┘ └────────────┘ └──────────┘ └─────────┘  │
└────────────────────────┬────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
  ┌───────────────┐ ┌──────────┐ ┌──────────────────┐
  │quality_checks │ │image_    │ │report_generator  │
  │.py            │ │utils.py  │ │.py               │
  │               │ │          │ │                  │
  │- Missing label│ │- Load img│ │- Rule-based      │
  │- Invalid bbox │ │- Draw box│ │- LLM (optional)  │
  │- Duplicates   │ │- Placehol│ │  Anthropic/OpenAI│
  │- Low conf.    │ │  der gen │ └──────────────────┘
  │- Quality score│ └──────────┘
  └───────────────┘
          │
  ┌───────────────┐
  │ sample_data/  │
  │ annotations   │
  │ .csv          │
  │ images/*.jpg  │
  └───────────────┘
```

---

## Tech Stack

- **Frontend:** Streamlit 1.35+
- **Data:** pandas, numpy
- **Visualization:** Plotly
- **Image Processing:** Pillow (PIL)
- **Quality Scoring:** Custom rule-based engine in `quality_checks.py`
- **Report Generation:** Rule-based + optional Anthropic Claude / OpenAI GPT

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/visiondata-qa.git
cd visiondata-qa

# 2. Create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Set an LLM API key for enhanced reports
export ANTHROPIC_API_KEY=sk-ant-...
# or
export OPENAI_API_KEY=sk-...

# 5. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**. Click **Use sample dataset** to see it in action immediately.

---

## Sample Dataset

The `sample_data/` folder ships with:

- **16 synthetic images** — procedurally generated colored scenes
- **annotations.csv** — 23 annotation rows with intentional quality issues:
  - Missing label (`img_011`)
  - Invalid bounding box with negative dimensions (`img_002`)
  - Tiny bounding box (30 px² — effectively noise)
  - Low-confidence annotation (confidence 0.38)
  - Exact duplicate annotation row
  - Missing image path (`img_012`)
  - Conflicting labels (two different classes on `img_005`)
  - Class imbalance (`person` significantly over-represented)

---

## Screenshots

| Overview | Quality Issues |
|---|---|
| *(screenshot)* | *(screenshot)* |

| Annotation Explorer | Dataset Insights |
|---|---|
| *(screenshot)* | *(screenshot)* |

---

## How This Maps to a Forward Deployed Engineer Role

A Forward Deployed Engineer (FDE) at Encord or a similar AI infrastructure company:

1. **Onboards customers** by helping them connect their existing data pipelines to the platform
2. **Unblocks customers** by quickly diagnosing why model training isn't working
3. **Builds lightweight tooling** that demonstrates the platform's value in hours, not weeks
4. **Consults on best practices** for annotation quality, ontology design, and dataset curation

VisionData QA demonstrates all four skills:
- It solves a real, high-frequency customer pain point (dirty annotations → failed training)
- It can be deployed in a customer's environment in under 5 minutes
- It generates an executive-friendly report the customer can share internally
- It surfaces integration opportunities (pipeline gates, Encord Active hooks)

---

## Future Improvements

- **REST API integration** — `POST /validate` endpoint for CI/CD pipeline gates
- **Cloud storage connectors** — S3, GCS, Azure Blob for large-scale dataset scanning
- **Active learning hooks** — Surface highest-uncertainty samples for re-annotation priority
- **Model feedback loop** — Import model predictions alongside ground truth for agreement scoring
- **Annotation consensus scoring** — Multi-annotator inter-annotator agreement (Cohen's Kappa, Fleiss' Kappa)
- **Production monitoring** — Drift detection on incoming inference annotations vs. training distribution
- **Ontology validation** — Check that labels conform to a predefined class taxonomy
- **COCO / Pascal VOC / YOLO format support** — Native parsing for popular annotation formats

---

## File Structure

```
visiondata-qa/
├── app.py                  # Streamlit application (main entry point)
├── quality_checks.py       # Annotation validation engine & scoring
├── report_generator.py     # Rule-based + LLM report generation
├── image_utils.py          # Image loading, bbox drawing, placeholder generation
├── generate_sample_data.py # One-time script to create sample CSV + images
├── sample_data/
│   ├── annotations.csv     # 23-row annotation CSV with intentional issues
│   └── images/             # Synthetic placeholder images (*.jpg)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## License

MIT — use freely, attribution appreciated.

---

*Built as a Forward Deployed Engineer prototype — demonstrating how AI dataset quality workflows can be operationalized in 1–2 days.*
