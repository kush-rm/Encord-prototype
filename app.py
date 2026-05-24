"""
VisionData QA — AI Dataset Quality & Annotation Review Tool
Streamlit app entry point.
"""

import os
import io
import sys
import zipfile
import tempfile

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# Local modules
import quality_checks as qc
import report_generator as rg
import image_utils as iu
import generate_sample_data

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionData QA",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: #1e293b;
    border-radius: 12px;
    padding: 18px 22px;
    border-left: 4px solid #3b82f6;
    margin-bottom: 8px;
  }
  .metric-card h3 { color: #94a3b8; font-size: 13px; margin: 0 0 4px; }
  .metric-card .value { color: #f1f5f9; font-size: 26px; font-weight: 700; }
  .score-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 18px;
  }
  .badge-green  { background: #166534; color: #86efac; }
  .badge-yellow { background: #713f12; color: #fde68a; }
  .badge-orange { background: #7c2d12; color: #fdba74; }
  .badge-red    { background: #7f1d1d; color: #fca5a5; }
  .feature-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
  }
  .feature-card h4 { color: #e2e8f0; margin-bottom: 6px; }
  .feature-card p  { color: #94a3b8; font-size: 13px; }
  .section-divider { border-top: 1px solid #1e293b; margin: 20px 0; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ─────────────────────────────────────────────────────────────────────

SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "sample_data", "annotations.csv")


def ensure_sample_data():
    if not os.path.exists(SAMPLE_CSV):
        generate_sample_data.generate()


def score_color(score: float) -> tuple[str, str]:
    if score >= 85:
        return "badge-green", "✅"
    elif score >= 65:
        return "badge-yellow", "⚠️"
    elif score >= 40:
        return "badge-orange", "🔶"
    else:
        return "badge-red", "❌"


def score_gauge(score: float) -> go.Figure:
    badge, _ = score_color(score)
    color_map = {
        "badge-green":  "#22c55e",
        "badge-yellow": "#eab308",
        "badge-orange": "#f97316",
        "badge-red":    "#ef4444",
    }
    needle_color = color_map[badge]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Quality Score", "font": {"color": "#94a3b8", "size": 14}},
        number={"font": {"color": "#f1f5f9", "size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": needle_color},
            "bgcolor": "#1e293b",
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 40],   "color": "#1f0a0a"},
                {"range": [40, 65],  "color": "#1f130a"},
                {"range": [65, 85],  "color": "#0f1f0a"},
                {"range": [85, 100], "color": "#0a1f12"},
            ],
            "threshold": {
                "line": {"color": needle_color, "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin=dict(l=20, r=20, t=20, b=20),
        font={"color": "#94a3b8"},
    )
    return fig


def load_df_from_upload(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def load_image_for_annotation(row: pd.Series, base_dir: str) -> tuple[Image.Image, bool]:
    path = str(row.get("image_path", ""))
    if path:
        # Try absolute path first, then relative to base_dir
        for candidate in [path, os.path.join(base_dir, path)]:
            if os.path.exists(candidate):
                return iu.load_image(candidate, fallback_id=str(row["image_id"]))
    return iu.generate_placeholder_image(str(row["image_id"])), False


# ── Sidebar ──────────────────────────────────────────────────────────────────────

def sidebar() -> tuple[pd.DataFrame | None, str]:
    with st.sidebar:
        st.markdown("## 🔍 VisionData QA")
        st.markdown("*AI Dataset Quality & Annotation Review*")
        st.divider()

        st.markdown("### Data Source")
        source = st.radio(
            "Choose dataset",
            ["Use sample dataset", "Upload my own CSV"],
            label_visibility="collapsed",
        )

        df = None
        base_dir = os.path.dirname(__file__)

        if source == "Use sample dataset":
            ensure_sample_data()
            if os.path.exists(SAMPLE_CSV):
                df = pd.read_csv(SAMPLE_CSV)
                st.success(f"Loaded sample data — {len(df)} rows")
                st.caption("Includes intentional quality issues for demo purposes.")
            else:
                st.error("Sample data not found. Run generate_sample_data.py first.")

        else:
            uploaded = st.file_uploader(
                "Upload annotations CSV",
                type=["csv"],
                help="CSV must include: image_id, image_path, label, bbox_x, bbox_y, bbox_w, bbox_h, confidence, annotator, split",
            )
            if uploaded:
                try:
                    df = load_df_from_upload(uploaded)
                    st.success(f"Loaded {len(df)} rows")
                except Exception as e:
                    st.error(f"Failed to read CSV: {e}")
            else:
                st.info("Upload a CSV to begin.")

        st.divider()
        st.markdown("### LLM Report")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        openai_key    = os.getenv("OPENAI_API_KEY", "")
        if anthropic_key:
            st.success("Anthropic API key detected — LLM report enabled.")
        elif openai_key:
            st.success("OpenAI API key detected — LLM report enabled.")
        else:
            st.info("No API key found — rule-based report will be used.")
        st.caption("Set ANTHROPIC_API_KEY or OPENAI_API_KEY env var to enable LLM reports.")

        st.divider()
        st.markdown("### About")
        st.caption(
            "VisionData QA is a Forward Deployed Engineer-style tool for reviewing "
            "computer vision annotation quality before model training."
        )

    return df, base_dir


# ── Landing page ─────────────────────────────────────────────────────────────────

def render_landing():
    st.markdown("""
<div style="text-align:center; padding: 40px 0 20px;">
  <h1 style="font-size:48px; font-weight:800; color:#f1f5f9; margin-bottom:8px;">
    🔍 VisionData QA
  </h1>
  <p style="font-size:20px; color:#94a3b8; margin-bottom:6px;">
    AI dataset quality review for computer vision teams
  </p>
  <p style="font-size:15px; color:#64748b; max-width:580px; margin:0 auto 32px;">
    Upload image annotations, detect quality issues, preview labels, and generate
    a model-readiness report — in seconds.
  </p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    cards = [
        ("🏷️", "Annotation Validation",
         "Automatically detect missing labels, invalid boxes, duplicates, and low-confidence annotations."),
        ("📊", "Dataset Insights",
         "Visualize class distribution, annotator coverage, split balance, and confidence histograms."),
        ("📄", "Deployment Report",
         "Generate an executive-ready dataset readiness report with risk analysis and next steps."),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3], cards):
        with col:
            st.markdown(f"""
<div class="feature-card">
  <div style="font-size:36px; margin-bottom:12px;">{icon}</div>
  <h4>{title}</h4>
  <p>{desc}</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈  Select **Use sample dataset** in the sidebar to see a live demo instantly.")


# ── Overview tab ─────────────────────────────────────────────────────────────────

def tab_overview(df: pd.DataFrame, results: dict):
    score = results["score"]
    badge, icon = score_color(score)

    col_metrics, col_gauge = st.columns([2, 1])

    with col_metrics:
        st.markdown("### Dataset at a Glance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Annotations", results["n_total"])
        m2.metric("Unique Images",     results["n_images"])
        m3.metric("Classes",           results["n_classes"])
        m4.metric("Quality Score",     f"{score}/100")

        st.markdown("<br>", unsafe_allow_html=True)

        # Split distribution
        if "split" in df.columns:
            split_counts = df["split"].value_counts().reset_index()
            split_counts.columns = ["Split", "Count"]
            fig = px.pie(
                split_counts, names="Split", values="Count",
                title="Train / Val / Test Split",
                color_discrete_sequence=["#3b82f6", "#8b5cf6", "#06b6d4"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#94a3b8"},
                legend={"font": {"color": "#94a3b8"}},
                title_font_color="#e2e8f0",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_gauge:
        st.markdown("### Readiness Score")
        st.plotly_chart(score_gauge(score), use_container_width=True)
        st.markdown(
            f"<div style='text-align:center;'>"
            f"<span class='score-badge {badge}'>{icon} {rg._readiness_label(score)}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### Top Issues Detected")
    issue_df = results["issue_summary"]
    top5 = issue_df[issue_df["Count"].apply(lambda x: isinstance(x, int) and x > 0)].head(5)
    if top5.empty:
        st.success("No critical issues found!")
    else:
        cols = st.columns(min(len(top5), 5))
        for col, (_, row) in zip(cols, top5.iterrows()):
            sev_color = {"High": "#ef4444", "Medium": "#f97316", "Low": "#eab308"}.get(row["Severity"], "#94a3b8")
            with col:
                st.markdown(f"""
<div class="metric-card" style="border-left-color:{sev_color}">
  <h3>{row['Issue Type']}</h3>
  <div class="value">{row['Count']}</div>
  <div style="color:{sev_color}; font-size:11px; margin-top:4px;">{row['Severity']}</div>
</div>
""", unsafe_allow_html=True)


# ── Quality Issues tab ────────────────────────────────────────────────────────────

def tab_quality_issues(results: dict):
    st.markdown("### Issue Summary")
    issue_df = results["issue_summary"].copy()

    # Color severity
    def style_severity(val):
        colors = {"High": "#fca5a5", "Medium": "#fdba74", "Low": "#fde68a"}
        bg = {"High": "#450a0a", "Medium": "#431407", "Low": "#422006"}
        return f"color:{colors.get(val, '')}; background:{bg.get(val, '')}"

    styled = issue_df.style.applymap(style_severity, subset=["Severity"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Row-Level Issue Flags")

    filter_options = [
        "All rows",
        "Has any issue",
        "Missing label",
        "Invalid bbox",
        "Missing image path",
        "Low confidence",
        "Tiny bbox",
        "Duplicate",
        "Conflicting label",
    ]
    selected_filter = st.selectbox("Filter by issue type", filter_options)

    flagged_df = results["flagged_df"]
    flag_col_map = {
        "Has any issue":      "has_issue",
        "Missing label":      "⚠ missing_label",
        "Invalid bbox":       "⚠ invalid_bbox",
        "Missing image path": "⚠ missing_image_path",
        "Low confidence":     "⚠ low_confidence",
        "Tiny bbox":          "⚠ tiny_bbox",
        "Duplicate":          "⚠ duplicate",
        "Conflicting label":  "⚠ conflicting_label",
    }

    display_df = flagged_df
    if selected_filter in flag_col_map:
        col = flag_col_map[selected_filter]
        display_df = flagged_df[flagged_df[col] == True]

    st.caption(f"Showing {len(display_df)} / {len(flagged_df)} rows")
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ── Annotation Explorer tab ───────────────────────────────────────────────────────

def tab_annotation_explorer(df: pd.DataFrame, results: dict, base_dir: str):
    st.markdown("### Annotation Explorer")
    st.caption("Select an image to preview its annotations and bounding boxes.")

    image_ids = sorted(df["image_id"].unique().tolist())
    selected_id = st.selectbox("Select image_id", image_ids)

    rows = df[df["image_id"] == selected_id]
    flagged = results["flagged_df"][results["flagged_df"]["image_id"] == selected_id]

    col_img, col_meta = st.columns([3, 2])

    with col_img:
        # Load image
        first_row = rows.iloc[0]
        img, is_real = load_image_for_annotation(first_row, base_dir)

        if not is_real:
            st.warning("⚠️ Image file not found — showing placeholder.")

        # Build annotation list for drawing
        annotations = []
        for _, ann_row in rows.iterrows():
            flag_row = flagged[flagged.index == ann_row.name]
            flags = {}
            for fc in ["⚠ missing_label", "⚠ invalid_bbox", "⚠ missing_image_path",
                       "⚠ low_confidence", "⚠ tiny_bbox", "⚠ duplicate", "⚠ conflicting_label"]:
                clean_key = fc.replace("⚠ ", "")
                flags[clean_key] = bool(flag_row[fc].values[0]) if not flag_row.empty and fc in flag_row else False
            annotations.append({
                "bbox_x":     ann_row.get("bbox_x"),
                "bbox_y":     ann_row.get("bbox_y"),
                "bbox_w":     ann_row.get("bbox_w"),
                "bbox_h":     ann_row.get("bbox_h"),
                "label":      ann_row.get("label"),
                "confidence": ann_row.get("confidence"),
                "flags":      flags,
            })

        rendered = iu.draw_bboxes(img, annotations)
        st.image(rendered, caption=f"Image: {selected_id}", use_container_width=True)

        # Legend
        st.markdown("""
**Box colors:** 🟢 Normal · 🟡 Low confidence · 🟠 Tiny box · 🔴 Invalid · 🟣 Conflicting label
""")

    with col_meta:
        st.markdown("#### Annotation Metadata")
        display_cols = [c for c in ["label", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                                    "confidence", "annotator", "split"] if c in rows.columns]
        st.dataframe(rows[display_cols].reset_index(drop=True), use_container_width=True)

        st.markdown("#### Issue Flags")
        flag_cols = [c for c in flagged.columns if c.startswith("⚠")]
        for _, flag_row in flagged[flag_cols].iterrows():
            issues = [c for c in flag_cols if flag_row[c]]
            if issues:
                for iss in issues:
                    st.error(f"{iss}")
            else:
                st.success("No issues detected for this annotation.")


# ── Dataset Insights tab ──────────────────────────────────────────────────────────

def tab_dataset_insights(df: pd.DataFrame, results: dict):
    st.markdown("### Dataset Insights")

    col1, col2 = st.columns(2)

    # Label distribution
    with col1:
        label_counts = df["label"].fillna("(missing)").value_counts().reset_index()
        label_counts.columns = ["Label", "Count"]
        fig = px.bar(
            label_counts, x="Label", y="Count",
            title="Label Distribution",
            color="Count",
            color_continuous_scale="Blues",
        )
        _dark_fig(fig)
        st.plotly_chart(fig, use_container_width=True)

        imb = results["counts"].get("class_imbalance_score", 0)
        if imb > 0.4:
            st.warning(f"⚠️ Class imbalance score: {imb:.0%} — minority classes may be under-represented.")

    # Confidence distribution
    with col2:
        conf_data = pd.to_numeric(df["confidence"], errors="coerce").dropna()
        fig2 = px.histogram(
            conf_data, nbins=20,
            title="Confidence Score Distribution",
            labels={"value": "Confidence"},
            color_discrete_sequence=["#3b82f6"],
        )
        fig2.add_vline(x=0.60, line_dash="dash", line_color="#ef4444",
                      annotation_text="Threshold (0.60)", annotation_font_color="#ef4444")
        _dark_fig(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    # Annotation count by annotator
    with col3:
        if "annotator" in df.columns:
            ann_counts = df["annotator"].value_counts().reset_index()
            ann_counts.columns = ["Annotator", "Count"]
            fig3 = px.bar(
                ann_counts, x="Annotator", y="Count",
                title="Annotations by Annotator",
                color="Annotator",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            _dark_fig(fig3)
            st.plotly_chart(fig3, use_container_width=True)

    # Split distribution
    with col4:
        if "split" in df.columns:
            split_counts = df["split"].value_counts().reset_index()
            split_counts.columns = ["Split", "Count"]
            fig4 = px.bar(
                split_counts, x="Split", y="Count",
                title="Train / Val / Test Split",
                color="Split",
                color_discrete_map={
                    "train": "#3b82f6",
                    "val":   "#8b5cf6",
                    "test":  "#06b6d4",
                },
            )
            _dark_fig(fig4)
            st.plotly_chart(fig4, use_container_width=True)

    # Bbox size distribution
    st.markdown("#### Bounding Box Size Distribution")
    w_col = pd.to_numeric(df["bbox_w"], errors="coerce")
    h_col = pd.to_numeric(df["bbox_h"], errors="coerce")
    area  = (w_col * h_col).dropna()
    area  = area[area > 0]
    if not area.empty:
        fig5 = px.histogram(
            area, nbins=30,
            title="Bounding Box Area Distribution (px²)",
            labels={"value": "Area (px²)"},
            color_discrete_sequence=["#8b5cf6"],
        )
        _dark_fig(fig5)
        st.plotly_chart(fig5, use_container_width=True)


def _dark_fig(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#94a3b8"},
        title_font_color="#e2e8f0",
        xaxis=dict(gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
        coloraxis_colorbar=dict(tickfont=dict(color="#94a3b8")),
    )


# ── Readiness Report tab ─────────────────────────────────────────────────────────

def tab_readiness_report(df: pd.DataFrame, results: dict):
    st.markdown("### Dataset Readiness Report")
    st.caption("Automatically generated — suitable for sharing with ML, product, and data teams.")

    col_btn, col_status = st.columns([1, 3])
    with col_btn:
        generate_btn = st.button("🚀 Generate Report", type="primary", use_container_width=True)
    with col_status:
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        openai_key    = os.getenv("OPENAI_API_KEY", "")
        if anthropic_key or openai_key:
            st.info("LLM-enhanced report will be generated.")
        else:
            st.info("Rule-based report will be generated (no API key found).")

    if generate_btn or st.session_state.get("report_generated"):
        if "cached_report" not in st.session_state or generate_btn:
            label_dist = dict(df["label"].fillna("(missing)").value_counts())
            split_dist = dict(df["split"].value_counts()) if "split" in df.columns else {}

            summary = {
                "score":              results["score"],
                "counts":             results["counts"],
                "n_total":            results["n_total"],
                "n_images":           results["n_images"],
                "n_classes":          results["n_classes"],
                "label_distribution": label_dist,
                "split_distribution": split_dist,
            }

            with st.spinner("Generating report..."):
                report_md = rg.generate_llm_report(summary)

            st.session_state["cached_report"] = report_md
            st.session_state["report_generated"] = True

        report_md = st.session_state["cached_report"]
        st.markdown(report_md)

        st.divider()
        st.download_button(
            label="⬇️ Download Report (Markdown)",
            data=report_md,
            file_name="visiondata_qa_report.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ── Main ─────────────────────────────────────────────────────────────────────────

def main():
    df, base_dir = sidebar()

    if df is None:
        render_landing()
        return

    # Run quality checks (cached on df hash)
    @st.cache_data(show_spinner="Running quality checks...")
    def _run_checks(df_json: str) -> dict:
        _df = pd.read_json(io.StringIO(df_json))
        return qc.run_all_checks(_df)

    results = _run_checks(df.to_json())

    if "error" in results:
        st.error(f"**Data error:** {results['error']}")
        if results.get("missing_columns"):
            st.write("Missing columns:", results["missing_columns"])
        return

    # Tabs
    tabs = st.tabs([
        "🏠 Overview",
        "🔎 Quality Issues",
        "🖼️ Annotation Explorer",
        "📊 Dataset Insights",
        "📄 Readiness Report",
    ])

    with tabs[0]:
        tab_overview(df, results)

    with tabs[1]:
        tab_quality_issues(results)

    with tabs[2]:
        tab_annotation_explorer(df, results, base_dir)

    with tabs[3]:
        tab_dataset_insights(df, results)

    with tabs[4]:
        tab_readiness_report(df, results)


if __name__ == "__main__":
    main()
