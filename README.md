<div align="center">

# 🌿 PlantGuard AI — Automated Plant Disease Detection Platform
### *Deep Learning Leaf Classification, Temperature Calibration, Grad-CAM Explainability & Safe Triage*

[![Python 3.13.15](https://img.shields.io/badge/Python-3.13.15-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15.0+cpu](https://img.shields.io/badge/PyTorch-2.15.0%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![torchvision 0.29.2+cpu](https://img.shields.io/badge/torchvision-0.29.2%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/vision/)
[![Streamlit 1.67.0](https://img.shields.io/badge/Streamlit-1.67.0-14543D?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas 3.1.1](https://img.shields.io/badge/Pandas-3.1.1-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Tests 16%2F16 Passing](https://img.shields.io/badge/Tests-16%2F16%20Passing-166534?style=for-the-badge)](./streamlit_app/tests/)
[![EfficientNet-B0](https://img.shields.io/badge/Model-EfficientNet--B0-0D766E?style=for-the-badge)](./streamlit_app/artifacts/model_bundle_v1/model_config.json)
[![15 Classes](https://img.shields.io/badge/Scope-15%20Classes%20%7C%203%20Crops-172B24?style=for-the-badge)](./streamlit_app/artifacts/model_bundle_v1/class_names.json)

<br/>

[![System Architecture](https://img.shields.io/badge/System_Architecture-14543D?style=for-the-badge)](#-system-architecture)
[![Model Architecture](https://img.shields.io/badge/Model_Architecture-0D766E?style=for-the-badge)](#-model-and-inference-architectures)
[![Step-by-Step Pipeline](https://img.shields.io/badge/Step--by--Step_Pipeline-52645A?style=for-the-badge)](#-step-by-step-end-to-end-workflow)
[![Benchmarks](https://img.shields.io/badge/Verified_Benchmarks-172B24?style=for-the-badge)](#-verified-model-benchmarks)
[![Local Setup](https://img.shields.io/badge/Local_Setup-166534?style=for-the-badge)](#-local-installation--setup)
[![Dataset](https://img.shields.io/badge/Dataset-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/emmarex/plantdisease)
[![Live App](https://img.shields.io/badge/Live_App-14543D?style=for-the-badge&logo=streamlit&logoColor=white)](https://plant-disease-detection-rj5rar8meyf8kc3nhxcg5z.streamlit.app/)

---

### 🌐 **Live Interactive Web Application**
👉 **[Launch PlantGuard AI on Streamlit Cloud](https://plant-disease-detection-rj5rar8meyf8kc3nhxcg5z.streamlit.app/)** 👈  
*[Explore Kaggle Notebook](./notebook/plant-disease-detection.ipynb) · [Streamlit App Entrypoint](./streamlit_app/app.py) · [Manifest & SHA-256 Checksums](./streamlit_app/artifacts/model_bundle_v1/manifest.json) · [`requirements.txt`](./streamlit_app/requirements.txt)*

</div>

---

## 📌 Table of Contents
- [Executive Summary](#-executive-summary)
- [Key Problems Addressed](#-key-problems-addressed)
- [System Architecture](#-system-architecture)
- [Model and Inference Architectures](#-model-and-inference-architectures)
- [Step-by-Step End-to-End Workflow](#-step-by-step-end-to-end-workflow)
- [Data Quality Audit & 20-Chart Visual EDA](#-data-quality-audit--20-chart-visual-eda)
- [Verified Model Benchmarks](#-verified-model-benchmarks)
- [Runtime Performance, Parity & Automated Tests](#-runtime-performance-parity--automated-tests)
- [Interactive UI / UX Design & Capabilities](#-interactive-ui--ux-design--capabilities)
- [Project Directory Structure](#-project-directory-structure)
- [Local Installation & Setup](#-local-installation--setup)
- [Author & Acknowledgements](#-author--acknowledgements)
- [Dataset Provenance, Safety & Disclaimer](#-dataset-provenance-safety--disclaimer)

---

## 🚀 Executive Summary

**PlantGuard AI** is an end-to-end plant leaf disease classification and decision-support prototype built in two decoupled stages: a reproducible **Part 1 Kaggle GPU Training & EDA Pipeline** ([`notebook/plant-disease-detection.ipynb`](./notebook/plant-disease-detection.ipynb)) and a Python-native **Part 2 Emerald & Ivory Streamlit Web Application** ([`streamlit_app/app.py`](./streamlit_app/app.py)) with **no Docker** required.

Trained on the audited **15-class PlantVillage dataset** across **3 crops** (Bell Pepper, Potato, Tomato; `20,638` valid images → **`20,624` unique images** after exact SHA-256 deduplication), the frozen `model_bundle_v1` artifact delivers:

1. **Calibrated Transfer-Learning Classification:** Benchmarks `EfficientNet-B0`, `MobileNetV3-Large`, and a scratch `BaselineCNN` under leak-free `StratifiedGroupKFold` (`70/15/15`) splits, selecting **`EfficientNet-B0`** (`4.03M` parameters, `15.61 MiB` `model.pt`) with temperature scaling (`T = 0.47896`). Achieves **`99.58%` Top-1 accuracy**, **`99.60%` Macro-F1**, and **`0.0034` ECE** on the locked **`n = 3,093`** studio PlantVillage test split.
2. **Integrity-Verified Offline-to-Online Bundle:** Every artifact file (`13` entries in [`manifest.json`](./streamlit_app/artifacts/model_bundle_v1/manifest.json), including `confusion_matrix.png`) is verified via SHA-256 checksums, bounded finite config checks, and `6/6` golden logit/probability parity (`max_logit_diff = 6.41e-06`, `max_prob_diff = 4.89e-07` on Windows CPU).
3. **Crop-Aligned Grad-CAM & Safe Triage Gating:** Renders on-demand, session-cached Grad-CAM overlays aligned to the `224×224` model crop with explicit correlation legends, thread-safe inference/Grad-CAM locking (`bundle.model_lock`), and strict expert-review gating (`draft_pending_agronomist_review` recommendations are withheld rather than displayed as advice).
4. **Honest Scope & Field-Readiness Disclosure:** Clearly states that **`99.58%` reflects controlled studio-background PlantVillage test images — not real-world field accuracy** — and flags known confounders such as dark/black-background clustering inside `Tomato_Late_blight`.

---

## 🔍 Key Problems Addressed

| Plant Disease ML Challenge | PlantGuard AI Solution |
| :--- | :--- |
| **38-Class Brief vs. 15-Class Dataset Discrepancy** | Audits the actual Kaggle PlantVillage folders programmatically and declares exact scope (`15` classes across Bell Pepper, Potato, Tomato) inside `model_config.json`, `metrics_summary.json`, and the UI. |
| **Data Leakage & Duplicate Inflation** | Removes `14` exact SHA-256 duplicates (`0` cross-class conflicts), avoids destructive perceptual-hash chaining (256-bit dHash logged for manual review only), and partitions with `StratifiedGroupKFold(group_id=sha256, seed=42)`. |
| **Non-Image Files & Background Confounders** | Excludes `1` non-image file (`Tomato__Tomato_YellowLeaf__Curl_Virus/svn-r6Yb5c`), normalizes `RGBA → RGB` safely, and audits dark/black-background clustering (`Tomato_Late_blight`) via EDA Chart 18 and Grad-CAM. |
| **Overconfident / Uncalibrated Predictions** | Fits post-hoc temperature scaling (`T = 0.47896`) on validation logits only, lowering validation ECE from `0.0938 → 0.0021` (`0.0034` on locked test), and enforces fail-closed policy checks on `policy_approved` and `min_confidence`. |
| **Offline-Online Preprocessing & Concurrency Drift** | Reuses exact `Resize(256) → CenterCrop(224) → ImageNet norm` config from `model_config.json`, guards both forward and backward Grad-CAM passes with `bundle.model_lock` (`threading.RLock`), and verifies `6/6` Kaggle-to-CPU parity. |
| **Unsafe Unreviewed Treatment Advice** | Stores `15/15` draft entries with `review_status = "draft_pending_agronomist_review"` (zero chemical brand names or dosages) and strictly blocks rendering until `review_status == "approved"`. |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Data Audit, Deduplication & Split Layer (Kaggle Notebook)"]
        A["PlantVillage Dataset\n(15 Classes | 20,638 Valid Images + 1 Non-Image)"] --> B["EXIF-Safe RGB Audit + Exact SHA-256\n(14 Excess Duplicates Dropped | 0 Cross-Class)"]
        B --> C["20-Chart Visual EDA Suite\n(Resolutions, Color, Blur, Dark-BG Audit)"]
        B --> D["StratifiedGroupKFold (seed=42)\n70% Train (14,438) | 15% Val (3,093) | 15% Test (3,093)"]
    end

    subgraph Training_Layer ["2. PyTorch GPU Training & Calibration Layer (Tesla T4)"]
        D --> E["3 Model Candidates Compared\n(EfficientNet-B0, MobileNetV3-Large, BaselineCNN)"]
        E --> F["Validation Selection\n(EfficientNet-B0 | Val Macro-F1 = 0.9954)"]
        F --> G["Temperature Scaling (T = 0.47896)\n+ Selective Risk Policy Check"]
        G --> H["Locked Test Evaluation (n = 3,093)\n+ Confusion Matrix & Grad-CAM Checks"]
    end

    subgraph Artifact_Layer ["3. Frozen Bundle & Integrity Layer (model_bundle_v1/)"]
        H --> I["model.pt (15.61 MiB state_dict)\nmodel_config.json & class_names.json"]
        H --> J["metrics_summary.json, confusion_matrix.png\nrecommendations.json (15 Draft Entries)"]
        I --> K["manifest.json (13 SHA-256 Hashes)\n+ examples/parity_reference.json (6 Samples)"]
        J --> K
        K --> L["core/bundle.py: load_model_bundle()\n(SHA-256, Schema, Finite Bounds & strict=True)"]
    end

    subgraph App_Layer ["4. Emerald & Ivory Streamlit App (streamlit_app/ | No Docker)"]
        L --> M1["Detect disease\nUpload, Quality Gate, Confidence & Grad-CAM"]
        L --> M2["Disease library\nSearch 15 Labels Grouped by Crop"]
        L --> M3["Model & performance\nTest Metrics, Matrix & Manifest Hashes"]
        L --> M4["Help & about\nPhoto Guide, Privacy & Non-Diagnostic Notice"]
    end
```

### Architecture Walkthrough (How the Layers Connect)
1. **Kaggle Training & Audit (`notebook/plant-disease-detection.ipynb`):** Performs programmatic integrity checks, drops `14` exact SHA-256 duplicates, generates `20` exploratory charts + `6` modeling/evaluation figures, freezes zero-leakage splits (`all_splits.csv` & `split_test.csv` hashed), trains and compares `3` CNNs on an `NVIDIA Tesla T4`, fits calibration temperature `T = 0.47896`, evaluates once on the locked test split, and exports the pristine backup to `model_bundle_v1/model_bundle_v1/`.
2. **Frozen Artifact Contract (`streamlit_app/artifacts/model_bundle_v1/`):** Stores the pure `state_dict` weights (`model.pt`), preprocessing and abstention policy (`model_config.json`), exact ordered class labels (`class_names.json`), locked metrics (`metrics_summary.json`), draft guidance (`recommendations.json`), extracted test confusion matrix (`confusion_matrix.png`), `6` parity reference images, and `manifest.json` (`13` SHA-256 hashes).
3. **Hardened Inference Core (`streamlit_app/core/`):** Verifies every mandatory manifest hash and finite configuration bound at startup (`load_model_bundle()`), enforces image magic-byte & size/decode checks (`validate_and_decode_image()`), shares a re-entrant lock (`bundle.model_lock`) between CPU inference and Grad-CAM hooks, aligns Grad-CAM heatmaps to the `224×224` crop (`map_cam_to_original()`), and gates draft guidance via `get_reviewed_guidance()`.
4. **Multipage Web Interface (`streamlit_app/app.py` + `streamlit_app/ui/`):** Renders 4 calm, accessible pages using the Emerald & Ivory design system (`ui/theme.py`, `ui/components.py`), Material Symbols icons (`:material/...:`, zero emojis), and session-state Grad-CAM caching keyed by `(img_key, bundle_version, model_name, predicted_class)`.

---

## 🧠 Model and Inference Architectures

```mermaid
flowchart LR
    subgraph Input_Gate ["Upload & Preprocessing (core/preprocess.py)"]
        U0["Leaf Image Upload\n(JPG / PNG, <= 10 MB)"] --> U1["validate_and_decode_image()\n(Magic Bytes + EXIF + RGB)"]
        U1 --> U2["assess_image_quality()\n(Blur / Brightness / Size Hints)"]
        U1 --> U3["Resize(256) -> CenterCrop(224)\n-> ImageNet Mean/Std Norm"]
    end

    subgraph Inference_Core ["Thread-Safe CPU Inference (core/inference.py & core/policy.py)"]
        U3 --> L0["acquire bundle.model_lock\n(threading.RLock)"]
        L0 --> M0["EfficientNet-B0\n(4,026,763 Params, eval())"]
        M0 --> C0["Logits / T (T = 0.47896)\n-> Softmax Probabilities"]
        C0 --> P0["evaluate_prediction_policy()\n(Fail-Closed Approval & Min-Conf Check)"]
    end

    subgraph Explain_Guidance ["Explainability & Safe Guidance"]
        P0 --> G0["generate_gradcam() (Cached)\nFinal Conv -> 224x224 Crop Overlay"]
        P0 --> K0["get_reviewed_guidance()\n(Shown Only if review_status == 'approved')"]
    end
```

| Model Candidate | Pretrained Weights | Parameters | Checkpoint Size | Role in Pipeline |
| :--- | :--- | :---: | :---: | :--- |
| **`efficientnet_b0`** *(Selected)* | `EfficientNet_B0_Weights.DEFAULT` | `4,026,763` | `15.63 MB` (`15.61 MiB` `model.pt`) | Final deployed model; highest validation Macro-F1 (`0.9954`) & compact CPU footprint |
| **`mobilenet_v3_large`** | `MobileNet_V3_Large_Weights.DEFAULT` | `4,221,247` | `16.29 MB` | Evaluated lightweight transfer baseline (`Val Macro-F1 = 0.9934`, faster median CPU latency `20.70 ms`) |
| **`baseline_cnn`** | From scratch (4-block CNN) | `392,751` | `1.51 MB` | Lower-bound control model (`Val Macro-F1 = 0.9139`) proving transfer-learning gain |

---

## 🔄 Step-by-Step End-to-End Workflow

### Step 1 — Inventory, File Integrity & Non-Image Quarantine
- Scans the Kaggle PlantVillage directory, checks for nested duplicate directories (`nested_mirror_audit.exists = false` on the Kaggle input), validates image headers/modes, skips `1` non-image file (`Tomato__Tomato_YellowLeaf__Curl_Virus/svn-r6Yb5c`), and logs all `20,638` valid `256×256` images (`20,637` JPEG + `1` RGBA PNG).

### Step 2 — Exact Deduplication & 20-Chart Visual EDA
- Computes exact SHA-256 digests and drops **`14` excess duplicate rows** (`Tomato_Late_blight`: `8`, `Tomato_healthy`: `6`; `0` cross-class hash conflicts), retaining **`20,624` unique images**. Logs `1` same-class 256-bit dHash review pair (`Hamming ≤ 8`) without auto-dropping.
- Renders **`20` visual EDA charts** (`notebook/plant-disease-detection.ipynb`, cells 16–75) covering split distribution, crop composition, raw leaf grid, resolutions, healthy-vs-diseased share, file formats/modes, compressed KB distribution, RGB profiles, brightness, contrast ECDF, Laplacian blur variance, Canny edge density, HSV hue/saturation, mean leaf pixel difference, feature correlation heatmap, Pareto class share, green vegetation ratio, **dark/black-background confounder audit**, inverse-frequency class weights, and duplicate review candidates.

### Step 3 — Zero-Leakage Stratified Grouped Split
- Partitions `20,624` unique images using `StratifiedGroupKFold` (`seed=42`, `group_id=sha256`), verifying disjoint `filepath`, `sha256`, and `group_id`:
  - **Train (`70.01%`):** `14,438` images
  - **Validation (`15.00%`):** `3,093` images (model selection, temperature scaling, abstention threshold check)
  - **Locked Test (`15.00%`):** `3,093` images (evaluated once at the end)
- Split manifest SHA-256 hashes:
  - `all_splits.csv`: `20852fb4db7ff81561231f9d45e9c5ae6a51af908db0ea5c05f36f13891fad58`
  - `split_test.csv`: `97b67ce24cd7e4d2561909105f26e8862b2e0d06f84eb70cf29895b2a182cc13`

### Step 4 — Model Training, Selection & Post-Hoc Calibration
- Trains `efficientnet_b0`, `mobilenet_v3_large`, and `baseline_cnn` on Kaggle **`NVIDIA Tesla T4`** (`torch 2.11.0+cu130`, `Python 3.13.16`, `numpy 2.1.3`).
- Selects **`efficientnet_b0`** on validation Macro-F1 (`0.9954`, best epoch `11`, `1,088.93s`).
- Fits validation temperature **`T = 0.47896`**, reducing NLL (`0.1170 → 0.0254`), Brier (`0.0230 → 0.0094`), and ECE (`0.0938 → 0.0021`), and verifies selective risk (`val coverage = 1.000`, `val risk = 0.005` at `min_confidence = 0.10`).

### Step 5 — Locked Test Evaluation & Bundle Export
- Runs single-pass evaluation on `3,093` locked test images, generates the confusion matrix and top-10 confused pairs, runs fresh reload parity (`6/6` samples, `max_logit_diff = 5.00e-06`), and writes `manifest.json` (`12` SHA-256 hashes in the raw Kaggle backup; `13` in the app bundle after extracting `confusion_matrix.png` verbatim from notebook cell 87).

### Step 6 — Python-Native Streamlit App & Automated Verification
- Serves the frozen `model_bundle_v1` in [`streamlit_app/`](./streamlit_app/) using `.venv` (`Python 3.13.15`) and CPU PyTorch wheels (`torch==2.15.0+cpu`), verified by `16/16` automated tests covering bundle tampering, policy failure modes, Kaggle parity, concurrent inference + Grad-CAM locking, and UI smoke checks.

---

## 📊 Data Quality Audit & 20-Chart Visual EDA

| Metric | Verified Value | Details |
| :--- | :---: | :--- |
| **Declared Dataset Scope** | `15` classes (`3` crops) | Bell Pepper (`2`), Potato (`3`), Tomato (`10`) |
| **Valid Images Audited** | `20,638` | `20,637` JPEG (`RGB`), `1` PNG (`RGBA`), `0` corrupt |
| **Non-Image Files Skipped** | `1` | `Tomato__Tomato_YellowLeaf__Curl_Virus/svn-r6Yb5c` |
| **Native Image Dimensions** | `256 × 256` (`100%`) | Resized to `256` and center-cropped to `224 × 224` at eval |
| **Exact SHA-256 Duplicates Removed** | `14` | `Tomato_Late_blight` (`8`), `Tomato_healthy` (`6`); `0` cross-class |
| **256-bit dHash Review Pairs** | `1` (`Hamming ≤ 8`) | Same-class only; retained for transparency, not auto-dropped |
| **Unique Clean Images Retained** | `20,624` | `14,438` train / `3,093` val / `3,093` test |
| **Largest / Smallest Class Ratio** | **`21.11×`** | `Tomato__Tomato_YellowLeaf__Curl_Virus` (`3,208`) vs. `Potato___healthy` (`152`) |
| **EDA Visual Charts Produced** | `20` (`26` total PNGs) | Cells `16–75` of [`plant-disease-detection.ipynb`](./notebook/plant-disease-detection.ipynb) |

---

## 🤖 Verified Model Benchmarks

### 1. Validation Model Comparison (`n = 3,093`, Kaggle `NVIDIA Tesla T4`)

| Model | Params | Ckpt Size | Best Epoch | Train Time | Val Top-1 ↑ | Val Top-3 ↑ | Val Bal. Acc ↑ | Val Macro-F1 ↑ | CPU p50 / p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🏆 `efficientnet_b0` (Selected)** | `4,026,763` | `15.63 MB` | `11` | `1,088.93s` | **0.9952** | `0.9987` | **0.9950** | **0.9954** | `29.11 / 30.68 ms` |
| **`mobilenet_v3_large`** | `4,221,247` | `16.29 MB` | `18` | `1,325.70s` | `0.9935` | **0.9994** | `0.9938` | `0.9934` | **`20.70`** / `33.70 ms` |
| **`baseline_cnn` (Scratch)** | `392,751` | `1.51 MB` | `15` | `1,074.59s` | `0.9298` | `0.9887` | `0.9316` | `0.9139` | `17.48 / 17.94 ms` |

### 2. Temperature Scaling Calibration on Validation (`efficientnet_b0`, `T = 0.47896`)

| Metric | Before Scaling | After Scaling | Change |
| :--- | :---: | :---: | :---: |
| **NLL ↓** | `0.1170` | **`0.0254`** | `-78.3%` |
| **Brier Score ↓** | `0.0230` | **`0.0094`** | `-59.1%` |
| **ECE ↓** | `0.0938` | **`0.0021`** | `-97.8%` |

### 3. Locked Test Metrics (`n = 3,093`, [`metrics_summary.json`](./streamlit_app/artifacts/model_bundle_v1/metrics_summary.json))

| Metric | Locked Test Value | Metric | Locked Test Value |
| :--- | :---: | :--- | :---: |
| **Top-1 Accuracy** | **`0.9958` (`99.58%`)** | **Test NLL (Calibrated)** | `0.0164` |
| **Top-3 Accuracy** | **`0.9990` (`99.90%`)** | **Test Brier (Calibrated)** | `0.0062` |
| **Balanced Accuracy** | **`0.9960` (`99.60%`)** | **Test ECE (Calibrated)** | **`0.0034`** |
| **Macro Precision** | `0.9961` | **Selective Coverage (`≥ 0.10`)** | `1.000` (`100%`) |
| **Macro Recall** | `0.9960` | **Selective Accuracy** | `0.9958` |
| **Macro-F1 / Weighted-F1** | **`0.9960` / `0.9958`** | **Total Misclassifications** | **`13` / `3,093`** |

**Top Confused Pairs (Locked Test — `13` total errors):** `3×` `Tomato_Late_blight → Tomato_Early_blight`, `2×` `Tomato_Early_blight → Tomato_Bacterial_spot`, and `1×` each across 8 remaining pairs.

<div align="center">

![Normalized Locked-Test Confusion Matrix (n = 3,093)](./streamlit_app/artifacts/model_bundle_v1/confusion_matrix.png)

*Normalized confusion matrix extracted verbatim from [`plant-disease-detection.ipynb`](./notebook/plant-disease-detection.ipynb) cell 87 (`12/15` classes round to `1.00`).*

</div>

> [!NOTE]
> These metrics measure **controlled studio-background PlantVillage images only** and are **NOT** validated field-photo accuracy. Because validation risk stayed `0.005` even at full coverage, the exported abstention threshold is permissive (`min_confidence = 0.10`) and **cannot reliably reject out-of-distribution (OOD), non-leaf, or field-background photos**. Dark/black-background images cluster inside `Tomato_Late_blight`, so inspect Grad-CAM overlays when interpreting predictions.

---

## ⚡ Runtime Performance, Parity & Automated Tests

### CPU Inference & Explainability Latency

| Environment & Operation | Measurement | Median (`p50`) | Tail (`p95`) |
| :--- | :--- | :---: | :---: |
| **Kaggle CPU — `efficientnet_b0` Classification** (`metrics_summary.json`) | Single-image eval | **`28.67 ms`** | `30.80 ms` |
| **Local Windows CPU — `efficientnet_b0` Classification** (`6` golden samples) | Warm CPU eval* | **`28.27 ms`** | `36.74 ms` |
| **Local Windows CPU — On-Demand Grad-CAM** (`6` golden samples) | Forward + backward hook* | **`119.62 ms`** | `157.07 ms` |

*\*Measured locally across the 6 golden samples before adding `bundle.model_lock` serialization overhead; interactive Streamlit browser render time is separate.*

### Export & Reload Parity

| Verification Check | Samples | `max_logit_diff` | `max_prob_diff` | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Kaggle Fresh Reload** (`strict=True`, Cell 91) | `6 / 6` | `5.00e-06` | `4.89e-07` | Passed |
| **Local Windows CPU** (`torch 2.15.0+cpu`, `test_inference.py`) | `6 / 6` | `6.41e-06` | `4.89e-07` | Passed |

### Automated Test Suite (`streamlit_app/tests/` — `16 / 16` Passing in `7.897s`)

| Test Module | Count | What Is Verified |
| :--- | :---: | :--- |
| [`test_bundle.py`](./streamlit_app/tests/test_bundle.py) | `7` | `13/13` SHA-256 manifest hashes, schema & exact class order, tampered/missing file rejection, missing mandatory manifest entries, invalid/non-finite policy bounds, and no forbidden chemical terms in `recommendations.json`. |
| [`test_inference.py`](./streamlit_app/tests/test_inference.py) | `7` | `6/6` Kaggle logit/prob parity, deterministic repeatability, corrupt/oversized/invalid-magic rejection, quality hints & ties, fail-closed unapproved policy, Grad-CAM crop alignment, and concurrent inference + Grad-CAM thread safety. |
| [`test_app.py`](./streamlit_app/tests/test_app.py) | `2` | Multi-page Streamlit `AppTest` smoke flow across pages and zero emojis in UI source (`ui/` & `app.py`). |

---

## 🎨 Interactive UI / UX Design & Capabilities

Styled with the **PlantGuard AI Design System V1.0 — Emerald & Ivory** ([`.streamlit/config.toml`](./streamlit_app/.streamlit/config.toml), [`ui/theme.py`](./streamlit_app/ui/theme.py), [`ui/components.py`](./streamlit_app/ui/components.py)): primary emerald (`#14543D`, hover `#10432F`), accent teal (`#0D766E`), ivory canvas (`#F7F8F3`), pure white flat cards (`#FFFFFF`, `#DCE5DD` border), dark ink (`#172B24`), muted slate (`#52645A`), Inter typography, Material Symbols (`:material/...:`), and accessible semantic status tokens (`#166534`, `#92400E`, `#B42318`).

```mermaid
sequenceDiagram
    autonumber
    actor User as Grower / Analyst
    participant App as streamlit_app/app.py
    participant Bundle as core/bundle.py (Cached)
    participant Core as core/preprocess, inference, gradcam, policy
    participant Artifacts as artifacts/model_bundle_v1/

    User->>App: Open PlantGuard AI (127.0.0.1:8501)
    App->>Bundle: load_model_bundle()
    Bundle->>Artifacts: Verify 13 SHA-256 hashes, config & model.pt (strict=True)
    Artifacts-->>Bundle: Verified EfficientNet-B0 + RLock + Metadata
    User->>App: Upload JPG / PNG & click Analyze leaf
    App->>Core: validate_and_decode_image() + assess_image_quality()
    App->>Core: predict_leaf_image() [under bundle.model_lock]
    Core-->>App: Top Predictions, Calibrated Confidence & Policy State
    App->>Core: generate_gradcam() (Session-Cached) + get_reviewed_guidance()
    Core-->>App: 224x224 Overlay + Pending-Review Gate
    App-->>User: Display Result Card, Legend & Action Controls
```

- **Detect disease (default):** Single-leaf JPG/PNG upload (`≤ 10 MB`), photo quality hints, primary `Analyze leaf` action, `"Model confidence"` bar with calibrated percentage, side-by-side **Original** and **Grad-CAM** (`224×224` crop) view with exact legend (*"Warmer colors indicate regions contributing to the selected class, not disease severity."*), gated guidance notice, and `Analyze another image` reset.
- **Disease library:** Searchable catalog of all `15` supported labels grouped by crop (`Bell Pepper`, `Potato`, `Tomato`) using readable display names (`format_display_label()`). Unreviewed entries display `Pending expert review`.
- **Model & performance:** Houses the locked PlantVillage benchmark (`n = 3,093`), extracted `confusion_matrix.png`, explicit studio-vs-field caveats, calibration summary (`T = 0.47896`), and SHA-256 manifest verification details.
- **Help & about:** Photo capture guidelines, privacy notes, supported crop scope, known dataset limitations, and non-diagnostic disclaimer.

---

## 📂 Project Directory Structure

```text
Plant Disease Detection/
├── README.md                                  # Project overview, architectures & benchmark guide
├── notebook/
│   └── plant-disease-detection.ipynb          # Part 1 Kaggle GPU notebook (95 cells, 20 EDA charts, 26 PNGs)
├── model_bundle_v1/
│   └── model_bundle_v1/                       # Pristine untouched Kaggle export backup (12 hashed files)
└── streamlit_app/                             # Part 2 deployment-ready app (Python-native, NO Docker)
    ├── app.py                                 # 4-page st.navigation entrypoint & Grad-CAM session cache
    ├── requirements.txt                       # Pinned CPU PyTorch & Streamlit dependencies
    ├── .python-version                        # Runtime target ("3.13")
    ├── .gitignore                             # Excludes .venv/, caches & local artifacts
    ├── .streamlit/
    │   └── config.toml                        # Emerald & Ivory light theme, 10 MB upload cap, XSRF on
    ├── core/
    │   ├── __init__.py
    │   ├── bundle.py                          # SHA-256 manifest check, finite bounds, RLock & strict loader
    │   ├── preprocess.py                      # Magic-byte/EXIF/RGB decoding & Resize(256)/CenterCrop(224)
    │   ├── inference.py                       # Locked CPU inference & temperature-scaled probabilities
    │   ├── gradcam.py                         # Locked Grad-CAM hooks & 224x224 crop-aligned overlay
    │   └── policy.py                          # Pretty labels, quality hints, fail-closed & guidance gates
    ├── ui/
    │   ├── __init__.py
    │   ├── theme.py                           # Design System V1.0 Emerald & Ivory CSS tokens
    │   └── components.py                      # Accessible header, cards, badges, bars & legends
    ├── artifacts/
    │   └── model_bundle_v1/                   # Active app bundle (13 hashed files incl. confusion_matrix.png)
    │       ├── model.pt                       # EfficientNet-B0 state_dict (16,365,971 bytes / 15.61 MiB)
    │       ├── model_config.json              # Preprocess, T=0.47896, abstention policy & provenance
    │       ├── class_names.json               # Exact 15-class output index ordering
    │       ├── metrics_summary.json           # Locked test metrics (n=3,093) & limitations
    │       ├── recommendations.json           # 15 draft entries pending agronomist review
    │       ├── confusion_matrix.png           # Extracted verbatim from notebook cell 87 (150,688 bytes)
    │       ├── manifest.json                  # 13 SHA-256 checksums + Kaggle framework metadata
    │       └── examples/                      # parity_reference.json + 6 golden sample JPGs
    └── tests/
        ├── test_bundle.py                     # 7 manifest, tampering, schema & KB safety tests
        ├── test_inference.py                  # 7 parity, policy, Grad-CAM & concurrency tests
        └── test_app.py                        # 2 Streamlit AppTest & zero-emoji UI checks
```

> [!TIP]
> For a deployment-only GitHub repository targeting **Streamlit Community Cloud**, push **only** the contents of `streamlit_app/` (excluding `.venv/`, `__pycache__/`, and `.pytest_cache/`) — omit the duplicate backup `model_bundle_v1/` and the `9.2 MB` notebook unless you want a monorepo.

---

## 💻 Local Installation & Setup

### 1. Create and Activate Virtual Environment *(Python 3.13)*
```powershell
# Windows (PowerShell) — run inside streamlit_app\
cd "streamlit_app"
py -3.13 -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
```
```bash
# macOS / Linux — run inside streamlit_app/
cd streamlit_app
python3.13 -m venv .venv
source .venv/bin/activate
```

### 2. Install CPU-Only Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(`requirements.txt` uses PyTorch's CPU wheel index and `opencv-python-headless`, avoiding CUDA downloads and Linux `libGL.so.1` issues.)*

### 3. Run the Automated Test Suite (`16` Tests)
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
*(Also compatible with `.\.venv\Scripts\python.exe -m pytest -q`.)*

### 4. Launch the Streamlit Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8501 --server.address=127.0.0.1
```
Open **`http://127.0.0.1:8501`** in your browser.

### 5. Deploy to Streamlit Community Cloud *(Without Docker)*
1. Push `streamlit_app/` contents (excluding `.venv/` and caches) to GitHub.
2. In **Streamlit Community Cloud**, select **New app**, choose your repository and branch, and set main file path to `streamlit_app/app.py` (or `app.py` if `streamlit_app/` is the repo root).
3. Select **Python `3.13`** (matching [`.python-version`](./streamlit_app/.python-version)) and click **Deploy**.
4. Smoke-test a live upload and record cold-start and warm-inference timings.

---

## 👨‍💻 Author & Acknowledgements

**Venkata Sai Ravish Punati**

---

## 📜 Dataset Provenance, Safety & Disclaimer

- **Dataset:** PlantVillage leaf disease image subset (**15 classes / 3 crops**: Bell Pepper, Potato, Tomato; `20,638` valid images audited on Kaggle). Kaggle training environment: `Python 3.13.16`, `torch 2.11.0+cu130`, `numpy 2.1.3`, `NVIDIA Tesla T4`.
- **Non-Diagnostic Prototype Notice:** **PlantGuard AI** is an **educational machine-learning demonstration and decision-support prototype**, **not** a certified plant pathology diagnostic tool or pesticide prescription system.
- **Expert Review Gate:** All `15/15` entries in [`recommendations.json`](./streamlit_app/artifacts/model_bundle_v1/recommendations.json) carry `review_status = "draft_pending_agronomist_review"` and are intentionally withheld from display until reviewed and approved by a qualified agricultural specialist.
- **Generalization Limitation:** Reported accuracy (`99.58%`) holds strictly on the controlled, studio-background PlantVillage test partition. Real-world field images (variable lighting, soil/clutter, multiple leaves, unseen crops or diseases) require separate external validation before operational agricultural use.
