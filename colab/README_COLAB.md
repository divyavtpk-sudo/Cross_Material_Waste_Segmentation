# Google Colab GPU Training Guide

Because training **DeepLabV3+ ResNet50 (512×512)** on CPU is too slow, use this 4-step workflow to train for free on a **Google Colab T4 GPU**, then bring the trained checkpoints and results back to your Windows laptop.

---

## Step 1: Upload the Bundle & Notebook to Google Drive
1. On your Windows PC, locate:
   - `colab/waste_code_only.zip` *(recommended, `0.24 MiB` — uploads in 1 second! Colab will download & preprocess TACO + ZeroWaste directly on Google's servers)*
     - *Alternative:* `colab/waste_colab_bundle.zip` (`2.18 GiB`, already preprocessed, if you prefer uploading from PC)
   - `colab/Waste_Segmentation_Colab.ipynb`
2. Open [Google Drive](https://drive.google.com/) and upload **`waste_code_only.zip`** directly into your **`MyDrive`** root folder (`MyDrive/waste_code_only.zip`).
3. Upload **`Waste_Segmentation_Colab.ipynb`** to Google Drive and double-click it to open with **Google Colaboratory**.

---

## Step 2: Enable Free GPU in Colab
1. In Colab, click **Runtime → Change runtime type**.
2. Set **Hardware accelerator** to **T4 GPU** (or any available GPU) and click **Save**.

---

## Step 3: Run the Notebook
1. Run the notebook cells from top to bottom (**Runtime → Run all** or cell by cell).
2. The notebook automatically:
   - Extracts the project to Colab's fast local SSD (`/content/Cross_Material_Waste_Segmentation`)
   - Runs a quick 1-batch `--dry-run` GPU sanity check
   - Trains your selected experiments (`zerowaste_to_taco`, `joint_baseline`, `open_set_glass_holdout`, etc.) with automatic `--resume` support
   - Runs post-hoc calibration (`src.evaluation.calibrate`) and cross-domain evaluation (`src.evaluation.cross_domain`)
   - Backs up `checkpoints/`, `results/`, and `database/waste_project.db` to **`MyDrive/waste_segmentation_outputs/`** after **every** experiment

> **Tip if Colab disconnects:** Just reconnect, re-run from the top, and keep `AUTO_RESUME = True` — it restores your latest checkpoints from `MyDrive/waste_segmentation_outputs/` and resumes automatically.

---

## Step 4: Download Trained Outputs Back to Windows
1. Download **`MyDrive/waste_segmentation_outputs/waste_colab_outputs.zip`** from Google Drive to your PC.
2. Extract it into `C:\Users\harib\Desktop\Cross_Material_Waste_Segmentation\` (overwrite `checkpoints/`, `results/`, and `database/waste_project.db` when prompted).
3. Launch your local dashboard to inspect predictions, graphs, and SQLite metrics:
   ```powershell
   streamlit run app/streamlit_app.py
   ```
