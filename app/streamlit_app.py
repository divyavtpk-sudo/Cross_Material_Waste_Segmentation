"""Interactive Streamlit dashboard for Cross-Material Open-Set Waste Segmentation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.taxonomy_mapping import TaxonomyMapper
from src.database.db_manager import DatabaseManager
from src.visualization.visualize_masks import blend_mask

try:
    import torch
    from src.inference.predict import predict_image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


st.set_page_config(
    page_title="Cross-Material Waste Segmentation",
    layout="wide",
)

st.title("Cross-Material Open-Set Waste Segmentation")
st.caption("Unified TACO + ZeroWaste Material Recognition & Unknown Material Detection")

mapper = TaxonomyMapper(ROOT / "configs" / "taxonomy.json")
db = DatabaseManager()

with st.sidebar:
    st.header("Inference Controls")
    ckpt_files = sorted((ROOT / "checkpoints").glob("*.pt"))
    ckpt_options = [str(p) for p in ckpt_files]
    selected_ckpt = st.selectbox(
        "Checkpoint",
        options=ckpt_options if ckpt_options else ["No checkpoints found"],
    )

    cal_files = sorted((ROOT / "results" / "tables").glob("calibration_*.json"))
    cal_options = ["None"] + [str(p) for p in cal_files]
    selected_cal = st.selectbox("Calibration File", options=cal_options)

    unknown_threshold = st.slider(
        "Open-Set Unknown Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.55,
        step=0.05,
    )
    overlay_alpha = st.slider(
        "Mask Overlay Alpha",
        min_value=0.10,
        max_value=0.90,
        value=0.55,
        step=0.05,
    )


tab_inspect, tab_results, tab_db, tab_taxonomy = st.tabs(
    ["Live Segmentation", "Cross-Domain Results", "Database Explorer", "Taxonomy & Reports"]
)

with tab_inspect:
    col_up, col_sample = st.columns(2)
    with col_up:
        uploaded = st.file_uploader("Upload waste image", type=["png", "jpg", "jpeg"])
    with col_sample:
        img_dir = ROOT / "datasets" / "processed" / "images"
        sample_imgs = (
            sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if img_dir.exists()
            else []
        )
        sample_choice = st.selectbox(
            "Or pick processed dataset sample",
            options=["None"] + [p.name for p in sample_imgs[:50]],
        )

    pil_img = None
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
    elif sample_choice != "None":
        pil_img = Image.open(ROOT / "datasets" / "processed" / "images" / sample_choice).convert("RGB")

    if pil_img is None:
        st.info("Upload an image or select a processed dataset sample to inspect segmentation.")
    elif not TORCH_AVAILABLE:
        st.warning("PyTorch is not installed in this environment. Displaying raw image only.")
        st.image(pil_img, caption="Input Image", use_container_width=True)
    elif not ckpt_files:
        st.warning("No trained checkpoint found in `checkpoints/`. Train a model first with `python -m src.training.train`.")
        st.image(pil_img, caption="Input Image", use_container_width=True)
    else:
        cal_path = Path(selected_cal) if selected_cal != "None" else None
        with st.spinner("Running open-set material segmentation..."):
            result = predict_image(
                pil_img,
                checkpoint_path=Path(selected_ckpt),
                unknown_threshold=unknown_threshold,
                calibration_path=cal_path,
            )

        rgb_arr = np.array(pil_img, dtype=np.uint8)
        overlay = blend_mask(rgb_arr, result["pred_mask"], mapper, alpha=overlay_alpha)

        c1, c2, c3 = st.columns(3)
        c1.image(rgb_arr, caption="Original Image", use_container_width=True)
        c2.image(overlay, caption="Material Segmentation Overlay", use_container_width=True)

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(result["unknown_score"], cmap="magma", vmin=0.0, vmax=1.0)
        ax.set_title("Open-Set Anomaly Score")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        c3.pyplot(fig)
        plt.close(fig)

        st.subheader("Material Area Breakdown (%)")
        breakdown_df = pd.DataFrame(
            [{"Material": k, "Area (%)": v} for k, v in result["class_breakdown_pct"].items()]
        )
        st.bar_chart(breakdown_df.set_index("Material"))

        if st.button("Save Prediction to SQLite Database"):
            out_dir = ROOT / "results" / "predictions"
            out_dir.mkdir(parents=True, exist_ok=True)
            src_name = uploaded.name if uploaded is not None else sample_choice
            stem = Path(src_name).stem
            mask_path = out_dir / f"{stem}_mask.png"
            overlay_path = out_dir / f"{stem}_overlay.png"
            Image.fromarray(result["pred_mask"], mode="L").save(mask_path)
            Image.fromarray(overlay, mode="RGB").save(overlay_path)

            total_px = max(result["pred_mask"].size, 1)
            mat_rows = []
            for cid, cname in mapper.id_to_name.items():
                px = int(np.sum(result["pred_mask"] == cid))
                mat_rows.append(
                    {
                        "material_name": cname,
                        "pixel_count": px,
                        "material_percentage": round(100.0 * px / total_px, 2),
                        "max_similarity_score": None,
                    }
                )
            unk_pct = float(result["class_breakdown_pct"].get(mapper.unknown_name, 0.0))
            pred_id = db.insert_prediction(
                uploaded_image_filename=src_name,
                model_version=Path(selected_ckpt).name,
                output_mask_path=str(mask_path),
                overlay_image_path=str(overlay_path),
                unknown_region_percentage=unk_pct,
                material_results=mat_rows,
            )
            st.success(f"Saved prediction #{pred_id} to waste_project.db")

with tab_results:
    paper_csv = ROOT / "results" / "tables" / "paper_comparison_table.csv"
    if paper_csv.exists():
        st.subheader("Paper Ablation & Open-Set Comparison")
        st.dataframe(pd.read_csv(paper_csv), use_container_width=True)

    comp_csv = ROOT / "results" / "tables" / "cross_domain_comparison.csv"
    if comp_csv.exists():
        st.subheader("Cross-Domain Performance Summary")
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True)
    elif not paper_csv.exists():
        st.info("Run `python -m src.evaluation.evaluate_all` or `python -m src.evaluation.cross_domain` to generate evaluation tables.")

    graph_files = sorted((ROOT / "results" / "graphs").glob("*.png"))
    if graph_files:
        cols = st.columns(min(len(graph_files), 2))
        for idx, gf in enumerate(graph_files):
            cols[idx % 2].image(str(gf), caption=gf.name, use_container_width=True)

    log_files = sorted((ROOT / "results" / "experiment_logs").glob("*_history.csv"))
    for lf in log_files:
        st.subheader(f"Training Curve: {lf.stem}")
        df = pd.read_csv(lf)
        if {"epoch", "loss_total", "val_loss"}.issubset(df.columns):
            st.line_chart(df.set_index("epoch")[["loss_total", "val_loss"]])

with tab_db:
    st.subheader("SQLite Database Summary (`database/waste_project.db`)")
    counts = db.get_table_counts()
    st.json(counts)

    st.markdown("#### Registered Datasets")
    ds_rows = db.list_datasets()
    if ds_rows:
        st.dataframe(pd.DataFrame(ds_rows), use_container_width=True)

    st.markdown("#### Experiments")
    exp_rows = db.list_experiments()
    if exp_rows:
        st.dataframe(pd.DataFrame(exp_rows), use_container_width=True)
    else:
        st.info("No experiment runs recorded yet.")

    st.markdown("#### Recent Predictions")
    pred_rows = db.list_predictions(limit=20)
    if pred_rows:
        st.dataframe(pd.DataFrame(pred_rows), use_container_width=True)
    else:
        st.info("No predictions recorded yet.")

with tab_taxonomy:
    st.subheader("Unified Material Taxonomy")
    tax_rows = [
        {
            "ID": c["id"],
            "Class": c["name"],
            "RGB Color": str(c["color"]),
            "Description": c["description"],
        }
        for c in mapper.classes
    ]
    tax_rows.append(
        {
            "ID": mapper.unknown_index,
            "Class": mapper.unknown_name,
            "RGB Color": str(list(mapper.id_to_color[mapper.unknown_index])),
            "Description": "Out-of-distribution / held-out open-set material",
        }
    )
    st.table(pd.DataFrame(tax_rows))

    for md_name in ("dataset_analysis.md", "methodology.md", "limitations.md"):
        md_path = ROOT / "reports" / md_name
        if md_path.exists():
            with st.expander(md_name):
                st.markdown(md_path.read_text(encoding="utf-8"))
