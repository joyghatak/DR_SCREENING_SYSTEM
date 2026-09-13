"""
AI Diabetic Retinopathy Screening System
═══════════════════════════════════════════
Streamlit medical-AI dashboard for automated fundus image screening.

Run with:  streamlit run app.py
"""
import sys
import json
import logging
from pathlib import Path
from io import BytesIO

import streamlit as st
import numpy as np
import cv2
import torch
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px

# ─── Path Setup ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import ModelRegistry, DEVICE
from src.pipeline import screen_fundus_image, CLASS_NAMES, QUALITY_NAMES, LESION_NAMES
from src.reporting import report_to_markdown, report_to_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Streamlit Page Configuration ────────────────────────────
st.set_page_config(
    page_title="AI DR Screening System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
/* Global */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Header gradient */
.main-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f766e 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    color: #f0fdfa;
    font-size: 2rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: #99f6e4;
    font-size: 1rem;
    margin: 0.5rem 0 0 0;
    font-weight: 400;
}

/* Status bar */
.status-bar {
    display: flex;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 1rem;
}
.status-chip {
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
}
.chip-ok { background: #064e3b; color: #6ee7b7; }
.chip-warn { background: #78350f; color: #fcd34d; }
.chip-err { background: #7f1d1d; color: #fca5a5; }
.chip-info { background: #1e3a5f; color: #93c5fd; }

/* Result cards */
.result-card {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin: 0.5rem 0;
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}
.result-card h3 {
    color: #94a3b8;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 0 0 0.5rem 0;
}
.result-value {
    font-size: 1.6rem;
    font-weight: 800;
    margin: 0;
    line-height: 1.2;
}
.result-sub {
    color: #94a3b8;
    font-size: 0.85rem;
    margin-top: 0.25rem;
}

/* Grade colors */
.grade-0 { color: #34d399; }
.grade-1 { color: #a3e635; }
.grade-2 { color: #fbbf24; }
.grade-3 { color: #fb923c; }
.grade-4 { color: #ef4444; }

/* Referable */
.ref-yes {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border-color: #ef4444;
}
.ref-no {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border-color: #34d399;
}

/* Quality */
.quality-good { color: #34d399; }
.quality-borderline { color: #fbbf24; }
.quality-ungradable { color: #ef4444; }
.quality-unknown { color: #94a3b8; }

/* Disclaimer */
.disclaimer {
    background: #1e293b;
    border-left: 4px solid #fbbf24;
    padding: 1rem 1.25rem;
    border-radius: 0 8px 8px 0;
    margin-top: 1.5rem;
    color: #e2e8f0;
    font-size: 0.85rem;
    line-height: 1.6;
}

/* Section headers */
.section-header {
    color: #e2e8f0;
    font-size: 1.1rem;
    font-weight: 700;
    padding: 0.75rem 0;
    border-bottom: 2px solid #334155;
    margin: 1.5rem 0 1rem 0;
}

/* Metric pill */
.metric-pill {
    display: inline-block;
    background: #1e293b;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 0.5rem 1rem;
    margin: 0.25rem;
    text-align: center;
}
.metric-pill .label { color: #94a3b8; font-size: 0.7rem; text-transform: uppercase; }
.metric-pill .value { color: #f1f5f9; font-size: 1rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ─── Model Registry (cached) ─────────────────────────────────
@st.cache_resource(show_spinner=False)
def init_registry():
    """Initialize and load the model registry. Cached across reruns."""
    # Search for the workspace root containing checkpoints
    search_paths = [
        PROJECT_ROOT.parent,  # Workspace root
        PROJECT_ROOT,
    ]

    registry = None
    for sp in search_paths:
        try:
            r = ModelRegistry(sp)
            if "grading" in r.paths:
                registry = r
                break
        except Exception:
            continue

    if registry is None:
        # Last resort: use parent directory
        registry = ModelRegistry(PROJECT_ROOT.parent)

    # Load essential models
    with st.spinner("🔬 Loading AI models..."):
        registry.load_required_models()

    return registry


# ─── Initialize ───────────────────────────────────────────────
registry = init_registry()


# ─── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔬 AI Diabetic Retinopathy Screening System</h1>
    <p>AI-assisted retinal screening and explainable risk assessment</p>
</div>
""", unsafe_allow_html=True)


# ─── System Status Bar ───────────────────────────────────────
def render_status_bar():
    """Show compact system status chips."""
    chips = []
    # Device
    dev = "🖥️ CUDA" if DEVICE.type == "cuda" else "💻 CPU"
    chips.append(f'<span class="status-chip chip-info">{dev}</span>')

    # Models
    for key, label in [
        ("grading", "Grading"),
        ("quality", "Quality"),
    ]:
        s = registry.status.get(key, "not_found")
        if s == "loaded":
            chips.append(f'<span class="status-chip chip-ok">✓ {label}</span>')
        elif s.startswith("error"):
            chips.append(f'<span class="status-chip chip-err">✗ {label}</span>')
        else:
            chips.append(f'<span class="status-chip chip-warn">○ {label}</span>')

    # Optional models
    opt_available = sum(1 for k in ["lesion_smp_MA", "vessel_smp", "localization_resnet"]
                        if k in registry.paths)
    chips.append(f'<span class="status-chip chip-info">📦 {opt_available} optional modules</span>')

    # Calibration
    if registry.calibration:
        chips.append(f'<span class="status-chip chip-ok">🎯 Calibrated</span>')

    st.markdown(f'<div class="status-bar">{"".join(chips)}</div>', unsafe_allow_html=True)


render_status_bar()


# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    debug_mode = st.toggle("🔧 Developer Mode", value=False)

    st.markdown("---")
    st.markdown("### 📋 System Information")
    st.markdown(f"**PyTorch:** {torch.__version__}")
    import torchvision
    st.markdown(f"**Torchvision:** {torchvision.__version__}")
    st.markdown(f"**Device:** `{DEVICE}`")
    if DEVICE.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        st.markdown(f"**GPU:** {props.name}")
        vram_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
        st.markdown(f"**VRAM:** {vram_bytes / (1024**3):.1f} GB")

    st.markdown("---")
    st.markdown("### 🧬 Loaded Models")
    for row in registry.get_status_table():
        icon = "✅" if row["Status"] == "loaded" else "🟡" if row["Status"] == "discovered" else "⭕"
        st.markdown(f"{icon} {row['Model']}")

    st.markdown("---")
    st.markdown(
        '<p style="color:#64748b;font-size:0.75rem;text-align:center;">'
        'AI DR Screening System v1.0<br>Research Prototype</p>',
        unsafe_allow_html=True,
    )


# ─── Main Content ─────────────────────────────────────────────

# Upload section
st.markdown('<div class="section-header">📷 Fundus Image Upload</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload a retinal fundus photograph",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="Accepted formats: PNG, JPEG, BMP, TIFF. Best results with high-quality fundus photographs.",
)

if uploaded is not None:
    # Load image
    pil_image = Image.open(uploaded).convert("RGB")
    image_np = np.array(pil_image)

    # Preview
    col_prev, col_info = st.columns([2, 1])
    with col_prev:
        st.image(pil_image, caption=f"📸 {uploaded.name}", width="stretch")
    with col_info:
        st.markdown(f"""
        <div class="result-card">
            <h3>Image Properties</h3>
            <p style="color:#e2e8f0;">
                <strong>File:</strong> {uploaded.name}<br>
                <strong>Size:</strong> {uploaded.size / 1024:.1f} KB<br>
                <strong>Dimensions:</strong> {image_np.shape[1]} × {image_np.shape[0]} px<br>
                <strong>Channels:</strong> {image_np.shape[2]}
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Run screening button
    st.markdown("")
    run_col, _ = st.columns([1, 2])
    with run_col:
        run_screening = st.button(
            "🚀 Run AI Screening",
            type="primary",
            width="stretch",
        )

    if run_screening:
        # ─── Run Pipeline ─────────────────────────────────
        with st.spinner("🔬 Running complete AI screening pipeline..."):
            result = screen_fundus_image(image_np, registry, uploaded.name)

        st.markdown('<div class="section-header">📊 Screening Results</div>', unsafe_allow_html=True)

        # ─── Quality Assessment ───────────────────────────
        quality = result.get("quality", {})
        q_status = quality.get("status", "UNKNOWN")
        q_class = {
            "GOOD": "quality-good",
            "BORDERLINE": "quality-borderline",
            "UNGRADABLE": "quality-ungradable",
        }.get(q_status, "quality-unknown")
        q_icon = {"GOOD": "✅", "BORDERLINE": "⚠️", "UNGRADABLE": "❌"}.get(q_status, "❓")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="result-card">
                <h3>Image Quality</h3>
                <p class="result-value {q_class}">{q_icon} {q_status}</p>
                <p class="result-sub">Sharpness: {quality.get('sharpness', 'N/A')} · Brightness: {quality.get('brightness', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)

        # ─── DR Grading ───────────────────────────────────
        grading = result.get("grading", {})
        grade = grading.get("grade", -1)
        grade_name = grading.get("grade_name", "N/A")
        raw_conf = grading.get("raw_confidence", 0)

        with col2:
            st.markdown(f"""
            <div class="result-card">
                <h3>DR Grade</h3>
                <p class="result-value grade-{grade}">Grade {grade} — {grade_name}</p>
                <p class="result-sub">Raw confidence: {raw_conf:.1%}</p>
            </div>
            """, unsafe_allow_html=True)

        # ─── Referable DR ─────────────────────────────────
        ref_dr = grading.get("referable_dr", False)
        ref_prob = grading.get("referable_probability", 0)
        ref_class = "ref-yes" if ref_dr else "ref-no"
        ref_icon = "⚠️ YES — Referral Recommended" if ref_dr else "✅ NO — No Referral Required"

        with col3:
            st.markdown(f"""
            <div class="result-card {ref_class}">
                <h3>Referable DR</h3>
                <p class="result-value" style="color:{'#fca5a5' if ref_dr else '#6ee7b7'};">{ref_icon}</p>
                <p class="result-sub">P(Grade≥2): {ref_prob:.1%}</p>
            </div>
            """, unsafe_allow_html=True)

        # ─── Calibration ──────────────────────────────────
        cal = result.get("calibration", {})
        if cal.get("applied"):
            cal_conf = cal.get("calibrated_confidence", 0)
            cal_grade_name = cal.get("calibrated_grade_name", "N/A")

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown(f"""
                <div class="result-card">
                    <h3>Calibrated Confidence</h3>
                    <p class="result-value" style="color:#60a5fa;">{cal_conf:.1%}</p>
                    <p class="result-sub">Temperature: {cal.get('temperature', 'N/A'):.4f} · ECE: {cal.get('calibrated_ece', 'N/A'):.4f}</p>
                </div>
                """, unsafe_allow_html=True)
            with col_c2:
                st.markdown(f"""
                <div class="result-card">
                    <h3>Calibration Quality</h3>
                    <p class="result-sub" style="color:#e2e8f0;">
                        Raw ECE: {cal.get('raw_ece', 'N/A'):.4f}<br>
                        Calibrated ECE: {cal.get('calibrated_ece', 'N/A'):.4f}<br>
                        Improvement: {((cal.get('raw_ece', 0) - cal.get('calibrated_ece', 0)) / max(cal.get('raw_ece', 1), 1e-8)) * 100:.1f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)

        # ─── Probability Distribution ─────────────────────
        st.markdown('<div class="section-header">📈 Probability Distribution</div>', unsafe_allow_html=True)

        probs = grading.get("probabilities", {})
        cal_probs = cal.get("calibrated_probabilities", {})

        if probs:
            fig = go.Figure()

            colors_raw = ["#34d399", "#a3e635", "#fbbf24", "#fb923c", "#ef4444"]
            colors_cal = ["#10b981", "#84cc16", "#f59e0b", "#f97316", "#dc2626"]

            fig.add_trace(go.Bar(
                x=list(probs.keys()),
                y=list(probs.values()),
                name="Raw Softmax",
                marker_color=colors_raw,
                opacity=0.85,
                text=[f"{v:.1%}" for v in probs.values()],
                textposition="outside",
                textfont=dict(size=12, color="#e2e8f0"),
            ))

            if cal_probs:
                fig.add_trace(go.Bar(
                    x=list(cal_probs.keys()),
                    y=list(cal_probs.values()),
                    name="Calibrated",
                    marker_color=colors_cal,
                    opacity=0.6,
                    text=[f"{v:.1%}" for v in cal_probs.values()],
                    textposition="outside",
                    textfont=dict(size=12, color="#93c5fd"),
                ))

            fig.update_layout(
                barmode="group",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Inter"),
                xaxis=dict(
                    title="DR Grade",
                    gridcolor="rgba(71,85,105,0.3)",
                ),
                yaxis=dict(
                    title="Probability",
                    range=[0, 1],
                    gridcolor="rgba(71,85,105,0.3)",
                ),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                ),
                height=380,
                margin=dict(l=50, r=20, t=50, b=50),
            )
            st.plotly_chart(fig, width="stretch")

        # ─── Visual Evidence ──────────────────────────────
        st.markdown('<div class="section-header">🔍 Visual Evidence</div>', unsafe_allow_html=True)

        vis_tabs = ["Original"]
        if result.get("enhanced_image") is not None:
            vis_tabs.append("Enhanced")
        if result.get("gradcam_overlay") is not None:
            vis_tabs.append("Grad-CAM")
        if result.get("vessel") and "mask" in result["vessel"]:
            vis_tabs.append("Vessels")

        # Check for lesion masks
        has_lesion_masks = False
        if result.get("lesion"):
            for ln, ld in result["lesion"].items():
                if isinstance(ld, dict) and "mask" in ld:
                    has_lesion_masks = True
                    break
        if has_lesion_masks:
            vis_tabs.append("Lesion Maps")

        if result.get("localization"):
            vis_tabs.append("Localization")

        tabs = st.tabs(vis_tabs)

        tab_idx = 0

        # Original
        with tabs[tab_idx]:
            st.image(image_np, caption="Original Fundus Image", width="stretch")
        tab_idx += 1

        # Enhanced
        if result.get("enhanced_image") is not None:
            with tabs[tab_idx]:
                ecol1, ecol2 = st.columns(2)
                with ecol1:
                    st.image(image_np, caption="Original", width="stretch")
                with ecol2:
                    st.image(result["enhanced_image"], caption="Enhanced (CLAHE + Denoising)", width="stretch")
            tab_idx += 1

        # Grad-CAM
        if result.get("gradcam_overlay") is not None:
            with tabs[tab_idx]:
                gcol1, gcol2 = st.columns(2)
                with gcol1:
                    st.image(image_np, caption="Original", width="stretch")
                with gcol2:
                    st.image(
                        result["gradcam_overlay"],
                        caption=f"Grad-CAM: Regions influencing '{grade_name}' prediction",
                        width="stretch",
                    )
                st.info(
                    f"🔬 Grad-CAM highlights the image regions that most influenced the "
                    f"**{grade_name}** prediction (confidence {raw_conf:.1%})."
                )
            tab_idx += 1

        # Vessels
        if result.get("vessel") and "mask" in result["vessel"]:
            with tabs[tab_idx]:
                vmask = result["vessel"]["mask"]
                vmask_vis = (vmask * 255).astype(np.uint8)
                # Resize to original
                vmask_vis = cv2.resize(vmask_vis, (image_np.shape[1], image_np.shape[0]))

                vcol1, vcol2 = st.columns(2)
                with vcol1:
                    st.image(image_np, caption="Original", width="stretch")
                with vcol2:
                    st.image(vmask_vis, caption="Vessel Segmentation Mask", width="stretch")

                vf = result["vessel"].get("vessel_fraction", 0)
                st.metric("Vessel Pixel Fraction", f"{vf:.4f}")
            tab_idx += 1

        # Lesion Maps
        if has_lesion_masks:
            with tabs[tab_idx]:
                lesion_cols = st.columns(min(4, len(result["lesion"])))
                for i, (ln, ld) in enumerate(result["lesion"].items()):
                    if isinstance(ld, dict) and "mask" in ld:
                        with lesion_cols[i % len(lesion_cols)]:
                            mask = ld["mask"]
                            mask_vis = (mask * 255).astype(np.uint8)
                            mask_vis = cv2.resize(mask_vis, (image_np.shape[1], image_np.shape[0]))
                            st.image(mask_vis, caption=f"{ln} Segmentation", width="stretch")
                            st.caption(f"Burden: {ld.get('burden', 0):.6f} · Max: {ld.get('max_activation', 0):.4f}")
            tab_idx += 1

        # Localization
        if result.get("localization"):
            with tabs[tab_idx]:
                loc = result["localization"]
                # Draw overlay
                overlay = image_np.copy()
                od_x, od_y = int(loc["od_x"]), int(loc["od_y"])
                fov_x, fov_y = int(loc["fovea_x"]), int(loc["fovea_y"])

                # Draw circles and labels
                cv2.circle(overlay, (od_x, od_y), max(15, image_np.shape[0] // 30),
                           (0, 255, 0), 3)
                cv2.putText(overlay, "OD", (od_x + 20, od_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                cv2.circle(overlay, (fov_x, fov_y), max(15, image_np.shape[0] // 30),
                           (255, 100, 100), 3)
                cv2.putText(overlay, "Fovea", (fov_x + 20, fov_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 100, 100), 2)

                st.image(overlay, caption="Optic Disc (green) & Fovea (red) Localization",
                         width="stretch")

                lcol1, lcol2 = st.columns(2)
                with lcol1:
                    st.metric("Optic Disc", f"({od_x}, {od_y}) px")
                with lcol2:
                    st.metric("Fovea", f"({fov_x}, {fov_y}) px")

        # ─── Lesion Evidence Table ────────────────────────
        if result.get("lesion"):
            st.markdown('<div class="section-header">🩸 Lesion Analysis</div>', unsafe_allow_html=True)

            lesion_data = []
            for ln in LESION_NAMES:
                ld = result["lesion"].get(ln, {})
                if isinstance(ld, dict) and "error" not in ld:
                    lesion_data.append({
                        "Lesion": ln,
                        "Full Name": {
                            "MA": "Microaneurysms",
                            "HE": "Haemorrhages",
                            "EX": "Hard Exudates",
                            "SE": "Soft Exudates",
                        }.get(ln, ln),
                        "Detected": "Yes" if ld.get("detected") else "No",
                        "Burden": f"{ld.get('burden', 0):.6f}",
                        "Max Activation": f"{ld.get('max_activation', 0):.4f}",
                    })

            if lesion_data:
                import pandas as pd
                df = pd.DataFrame(lesion_data)
                st.dataframe(df, width="stretch", hide_index=True)

        # ─── Screening Recommendation ─────────────────────
        st.markdown('<div class="section-header">📋 Screening Recommendation</div>', unsafe_allow_html=True)

        if ref_dr:
            st.markdown(f"""
            <div class="result-card ref-yes">
                <h3>⚠️ Referral Recommended</h3>
                <p style="color:#fca5a5;font-size:1rem;">
                    The AI system detected <strong>{grade_name}</strong> (Grade {grade})
                    with calibrated confidence {cal.get('calibrated_confidence', raw_conf):.1%}.
                    This indicates <strong>referable diabetic retinopathy</strong>.
                    Clinical evaluation by a qualified ophthalmologist is recommended.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card ref-no">
                <h3>✅ No Referral Required</h3>
                <p style="color:#6ee7b7;font-size:1rem;">
                    The AI system classified this as <strong>{grade_name}</strong> (Grade {grade}).
                    No referable diabetic retinopathy was detected.
                    Routine follow-up is recommended.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ─── Pipeline Timing ──────────────────────────────
        timings = result.get("timings", {})
        if timings:
            total = sum(timings.values())
            timing_html = ""
            for step, t in timings.items():
                timing_html += f'<span class="metric-pill"><span class="label">{step}</span><br><span class="value">{t:.0f}ms</span></span>'
            timing_html += f'<span class="metric-pill"><span class="label">Total</span><br><span class="value">{total:.0f}ms</span></span>'
            st.markdown(f'<div style="margin:1rem 0;">{timing_html}</div>', unsafe_allow_html=True)

        # ─── Report Downloads ─────────────────────────────
        st.markdown('<div class="section-header">📥 Report Downloads</div>', unsafe_allow_html=True)

        report_data = result.get("report", {})
        md_report = report_to_markdown(report_data)
        json_report = report_to_json(report_data)

        dcol1, dcol2 = st.columns(2)
        with dcol1:
            st.download_button(
                label="📄 Download Markdown Report",
                data=md_report,
                file_name=f"DR_Report_{uploaded.name.split('.')[0]}.md",
                mime="text/markdown",
                width="stretch",
            )
        with dcol2:
            st.download_button(
                label="📋 Download JSON Report",
                data=json_report,
                file_name=f"DR_Report_{uploaded.name.split('.')[0]}.json",
                mime="application/json",
                width="stretch",
            )

        # ─── Debug Mode ───────────────────────────────────
        if debug_mode:
            st.markdown('<div class="section-header">🔧 Developer Diagnostics</div>', unsafe_allow_html=True)

            with st.expander("🗂️ Workspace Discovery", expanded=False):
                st.json({k: str(v) for k, v in registry.paths.items()})

            with st.expander("📊 Model Status", expanded=False):
                import pandas as pd
                st.dataframe(pd.DataFrame(registry.get_status_table()), width="stretch", hide_index=True)

            with st.expander("⚙️ Config", expanded=False):
                st.json(registry.config)

            with st.expander("🎯 Calibration", expanded=False):
                st.json(registry.calibration)

            with st.expander("🧠 Grading Raw Output", expanded=False):
                st.json({
                    "logits": grading.get("logits", []),
                    "raw_probabilities": grading.get("probabilities", {}),
                    "calibrated_probabilities": cal.get("calibrated_probabilities", {}),
                })

            with st.expander("⏱️ Timings", expanded=False):
                st.json(timings)

            with st.expander("❌ Errors", expanded=False):
                errors = result.get("errors", [])
                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    st.success("No errors during pipeline execution")

            with st.expander("📋 Grad-CAM Details", expanded=False):
                st.write(f"**Status:** {result.get('gradcam_status', 'N/A')}")
                st.write(f"**Target Layer:** features.8 (EfficientNet-B0 final conv block)")
                if result.get("gradcam_heatmap") is not None:
                    st.write(f"**Heatmap shape:** {result['gradcam_heatmap'].shape}")
                    st.write(f"**Heatmap range:** [{result['gradcam_heatmap'].min():.4f}, {result['gradcam_heatmap'].max():.4f}]")

else:
    # No image uploaded — show placeholder
    st.markdown("""
    <div class="result-card" style="text-align:center;padding:3rem;">
        <h3 style="font-size:1.2rem;">Upload a Fundus Image to Begin</h3>
        <p style="color:#94a3b8;font-size:0.95rem;margin-top:0.5rem;">
            Drag and drop or click the upload area above.<br>
            Supported formats: PNG, JPEG, BMP, TIFF
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Show model compatibility table in a collapsed section
    with st.expander("📊 Model Compatibility Report", expanded=False):
        import pandas as pd
        st.dataframe(
            pd.DataFrame(registry.get_status_table()),
            width="stretch",
            hide_index=True,
        )

# ─── Disclaimer (always visible) ─────────────────────────────
st.markdown("""
<div class="disclaimer">
    <strong>⚠️ Medical Disclaimer:</strong> This application is an AI-assisted screening/research prototype.
    It does not replace professional ophthalmological examination or diagnosis.
    Clinically significant findings should be reviewed by a qualified eye-care professional.
    This system must not be used as the sole basis for clinical decisions.
</div>
""", unsafe_allow_html=True)

# ─── Technical Model Information (expandable) ────────────────
with st.expander("ℹ️ Technical Model Information"):
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        st.markdown("**Production Grading Model**")
        st.markdown("EfficientNet-B0 · 5-class · 224×224")
        st.markdown(f"Parameters: ~4M · Size: ~15.3 MB")
        st.markdown(f"Val QWK: 0.857 · Val Acc: 74.3%")

        st.markdown("**Quality Model**")
        st.markdown("ResNet18 · 3-class · 224×224")

    with tcol2:
        st.markdown("**Segmentation Models**")
        st.markdown("UNet++ (timm-efficientnet-b0) · 256×256")
        st.markdown("4 lesion types: MA, HE, EX, SE")

        st.markdown("**Vessel Segmentation**")
        st.markdown("UNet++ (timm-efficientnet-b0) · 256×256")

        st.markdown("**Localization**")
        st.markdown("ResNet18-based · 224×224 · 4 coords")

    st.markdown("**Calibration**")
    if registry.calibration:
        st.markdown(
            f"Temperature: {registry.calibration.get('temperature', 'N/A'):.4f} · "
            f"Raw ECE: {registry.calibration.get('raw_ece', 'N/A'):.4f} · "
            f"Calibrated ECE: {registry.calibration.get('calibrated_ece', 'N/A'):.4f}"
        )
    else:
        st.markdown("Calibration data not found")
