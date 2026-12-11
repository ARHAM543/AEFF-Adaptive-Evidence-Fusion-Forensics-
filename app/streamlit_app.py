import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io
import sys
from pathlib import Path

# Setup paths
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from pipeline import AEFFPipeline

st.set_page_config(
    page_title="AEFF - Adaptive Evidence-Fusion Forensics",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .verdict-synthetic {
        color: #DC2626;
        font-weight: 800;
        font-size: 1.6rem;
    }
    .verdict-real {
        color: #16A34A;
        font-weight: 800;
        font-size: 1.6rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    checkpoints_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    pipeline = AEFFPipeline(checkpoint_dir=str(checkpoints_dir))
    return pipeline

def main():
    st.markdown('<div class="main-title">AEFF: Adaptive Evidence-Fusion Forensics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Multi-Branch Generative Image Forensics · Attribution · Open-Set Recognition</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙️ Configuration")
        st.markdown("**Forensic Architecture:**")
        st.markdown("- **Spatial Branch**: EfficientNet-B0")
        st.markdown("- **Frequency Branch**: 2D FFT + CNN")
        st.markdown("- **Residual Branch**: Laplacian Noise + CNN")
        st.markdown("- **Representation Branch**: Projection Embedding")
        st.markdown("- **Fusion**: Adaptive Evidence Fusion (MLP)")
        st.markdown("---")
        device_str = "CUDA (RTX 3050)" if torch.cuda.is_available() else "CPU"
        st.info(f"Execution Device: **{device_str}**")

    pipeline = load_pipeline()

    uploaded_file = st.file_uploader(
        "Upload an Image for Forensic Analysis (JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        col_img, col_forensics = st.columns([1, 2])

        with col_img:
            st.image(image, caption="Uploaded Image", use_container_width=True)
            st.caption(f"Dimensions: {image.width} × {image.height} | Mode: {image.mode}")

        with st.spinner("Executing Multi-Branch Forensic Analysis & Evidence Fusion..."):
            report = pipeline.analyze_image(image)

        with col_forensics:
            st.subheader("📋 Executive Forensic Summary")

            auth = report["authenticity"]
            uncertainty = report["uncertainty"]
            family = report["family"]
            gen = report["generator_attribution"]

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Authenticity Verdict:**")
                if auth["verdict"] == "Synthetic":
                    st.markdown(f'<div class="verdict-synthetic">SYNTHETIC ({auth["p_synthetic"]*100:.1f}%)</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="verdict-real">REAL ({auth["p_real"]*100:.1f}%)</div>', unsafe_allow_html=True)

            with c2:
                st.markdown("**Generative Family:**")
                st.markdown(f"### {family['verdict']}")
                if family["probabilities"]:
                    st.caption(f"GAN: {family['probabilities']['GAN']*100:.1f}% | Diffusion: {family['probabilities']['Diffusion']*100:.1f}%")

            with c3:
                st.markdown("**Attributed Generator:**")
                st.markdown(f"### {gen['verdict']}")
                if gen["open_set_details"]:
                    status = gen["open_set_details"]["status"]
                    if gen["open_set_details"]["is_unseen"]:
                        st.warning(f"⚠️ {status}")
                    else:
                        st.success(f"✓ {status}")

            st.markdown("---")
            st.markdown(f"**Forensic Assessment:** {report['final_assessment']}")
            st.info(f"**Uncertainty Assessment:** {uncertainty['uncertainty_level']} ({uncertainty['description']})")

        # Visual Forensic Evidence
        st.markdown("---")
        st.subheader("🔬 Visual Forensic Evidence & Branch Decomposition")

        vcol1, vcol2, vcol3 = st.columns(3)

        with vcol1:
            st.markdown("##### 1. Frequency Log Spectrum (2D FFT)")
            freq_map = report["visual_artifacts"]["freq_spectrum"]
            fig_f, ax_f = plt.subplots(figsize=(4, 4))
            ax_f.imshow(freq_map, cmap="inferno")
            ax_f.axis("off")
            st.pyplot(fig_f)
            st.caption("Captures spectral grid artifacts, Fourier energy symmetry, and generative periodicity.")

        with vcol2:
            st.markdown("##### 2. Laplacian High-Pass Residual Map")
            res_map = report["visual_artifacts"]["residual_map"]
            # Normalize for display
            res_disp = (res_map - res_map.min()) / (res_map.max() - res_map.min() + 1e-8)
            fig_r, ax_r = plt.subplots(figsize=(4, 4))
            ax_r.imshow(res_disp)
            ax_r.axis("off")
            st.pyplot(fig_r)
            st.caption("Isolates camera sensor PRNU noise, high-frequency texture anomalies, and synthetic smoothness.")

        with vcol3:
            st.markdown("##### 3. Adaptive Branch Fusion Weights")
            branches = list(report["branch_evidence"].keys())
            weights = [report["branch_evidence"][b]["learned_weight"] for b in branches]
            
            fig_w, ax_w = plt.subplots(figsize=(4, 3.2))
            bars = ax_w.bar([b.capitalize() for b in branches], weights, color=["#3B82F6", "#8B5CF6", "#EC4899", "#10B981"])
            ax_w.set_ylabel("Reliability Weight (w_i)")
            ax_w.set_ylim(0, 1.0)
            for bar in bars:
                yval = bar.get_height()
                ax_w.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.2f}", ha='center', va='bottom', fontsize=9)
            plt.xticks(rotation=20)
            st.pyplot(fig_w)
            st.caption("Dynamically assigned branch weights based on confidence, entropy, and inter-branch agreement.")

if __name__ == "__main__":
    main()

