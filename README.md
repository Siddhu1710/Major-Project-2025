# Explainable AI-based Glioma Prognosis Prediction

![Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Paper](https://img.shields.io/badge/Paper-Under%20Review-yellow)

> An AI-driven framework for glioma prognosis prediction integrating machine learning, deep learning, and Explainable AI techniques on clinical and molecular biomarker datasets.

---

> This repository is a copy of [ChitrakshiRathi12/Explainable-AI-based-Glioma-Prognosis-Prediction-](https://github.com/ChitrakshiRathi12/Explainable-AI-based-Glioma-Prognosis-Prediction-). See [Authors](#authors) for credit.

## Overview

Gliomas account for 30–33% of all brain tumors and nearly 78% of malignant brain tumors in adults. Accurate prognosis prediction is critical for personalized treatment planning, yet conventional diagnostic methods rely on invasive procedures and manual interpretation. This research addresses that gap by building a comprehensive ML/DL pipeline over the TCGA and CGGA datasets, enhanced with six feature selection and explainability techniques to identify the most prognostically significant biomarkers.

The best-performing configuration — **XGBoost with PCA-based feature selection** — achieves an ROC-AUC score above **0.98**, demonstrating strong discriminative capability between Glioblastoma Multiforme (GBM) and Lower Grade Glioma (LGG).

---

## Research Paper

**Title:** Explainable AI-based Glioma Prognosis Prediction

**Authors:** Chitrakshi Surendra Rathi (Capgemini, India) · Valentina Rani Basker (St. Francis Institute of Technology)

**Status:** 🔬 Under preparation for submission to a peer-reviewed journal (IEEE / Springer)

---

## Key Results

These are the results reported by the authors. The datasets and saved outputs are not included here, so they cannot be reproduced from this repository alone.

| Model | Best Feature Selection | Highlight Metric |
|---|---|---|
| XGBoost | PCA | ROC-AUC > 0.98, MCC > 0.98 |
| CNN | PCA | High precision and recall |
| RNN | PCA | MCC and Kappa > 0.85 |
| GBM | PFI | Stable across all metrics |
| SVM | Correlation | ROC-AUC > 0.85 |

**Top prognostic biomarkers identified:** IDH1, Age at Diagnosis, TP53, EGFR, ATRX, PTEN

---

## Methodology

### Datasets
- **TCGA** — 839 records, 23 features after preprocessing
- **CGGA** — 286 complete patient records
- Features include clinical data (age, gender, race) and genetic biomarkers (IDH1, TP53, ATRX, EGFR, PTEN, CIC, and others)
- Target classes: Glioblastoma Multiforme (GBM) and Lower Grade Glioma (LGG)

### Pipeline

```
Dataset → Preprocessing → Augmentation → Train/Test Split (70:30)
       → Feature Extraction → Model Training → Evaluation
```

### Data Preprocessing
- Missing value imputation using statistical methods
- Label encoding and one-hot encoding for categorical features
- Numerical feature normalization
- Data augmentation to prevent overfitting

### Feature Selection & XAI Methods

| Method | Purpose |
|---|---|
| Mutual Information (MI) | Captures nonlinear dependencies between features and target |
| Pearson Correlation (PCC) | Measures linear correlation; identified IDH1, TP53, ATRX as key |
| Principal Component Analysis (PCA) | Dimensionality reduction while retaining maximum variance |
| SHAP | Shapley-value-based global feature importance explanation |
| LIME | Local surrogate model for per-instance prediction explanation |
| Permutation Feature Importance (PFI) | Importance via accuracy drop on feature shuffling |

### Models Implemented
- **SVM** — Hyperplane-based binary classification
- **XGBoost** — Regularized gradient boosted decision trees
- **GBM** — Sequential weak learner ensemble
- **CNN** — Spatial feature learning via convolution layers
- **RNN** — Sequential dependency modelling via hidden states
- **KNN** and **Random Forest** — Additional comparison models

`Model_selection.py` also compares models automatically with AutoGluon.

### Evaluation Metrics
Accuracy, Precision, Recall, F1-Score, ROC-AUC, Log Loss, MCC, Kappa Score, Specificity

---

## Repository Structure

| Path | Contents |
|---|---|
| `Data_Split.py` | Splits the augmented dataset 70:30 into training and test files |
| `Feature_Selection/` | Training and test scripts for each feature selection method |
| `Models/` | One folder per model, with a training and a test script for each method |
| `Feature_selection.py` | Compares accuracy across models and methods |
| `Model_selection.py` | AutoGluon model comparison |
| `AutogluonModels/`, `catboost_info/` | Files saved by earlier training runs |

---

## Installation

```bash
git clone https://github.com/Siddhu1710/Major-Project-2025.git
cd Major-Project-2025

python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

pip install tensorflow scikit-learn xgboost autogluon catboost shap lime pandas numpy matplotlib seaborn
```

---

## Usage

The scripts read their data from fixed paths such as `C:\Users\Chitrakshi\Downloads\train_data.csv`. **Change these paths to your own before running anything.** You also need the augmented TCGA dataset, `augmented_TCGA_GBM_LGG_Mutations_5x.csv`, which is not included.

```bash
# 1. Create the training and test files
python Data_Split.py

# 2. Train and test one model, for example XGBoost with the PCA features
cd Models/XGBoost
python XGBoost_PCA_test.py

# 3. Compare feature selection methods for that model
python XGBoost_Comparison.py
```

Each test script imports its matching training script, so running the test script trains the model too. `RNN` and `SVM` have comparison scripts as well.

`Feature_selection.py` imports scripts from several model folders, so those folders must be on your `PYTHONPATH`.

---

## Findings Summary

- **PCA** was the best-performing feature selection technique for CNN, RNN, and XGBoost — achieving ROC-AUC scores consistently above 0.98 for XGBoost
- **PFI** delivered the best results for GBM by identifying the most impactful features
- **Correlation-based** selection worked best for SVM by improving class separation
- **LIME** underperformed relative to other methods, particularly in MCC and Kappa metrics
- SHAP analysis confirmed **IDH1, Age at Diagnosis, TP53, and PTEN** as the most critical prognostic features
- XGBoost + PCA achieved the best overall results across all evaluation metrics, with minimal log loss

---

## Limitations

- The split is made after the dataset has been augmented. Near-copies of the same patient can land in both the training and test sets, which can make the scores look better than they would on new patients.
- This is a research project and has not been clinically validated.

---

## Clinical Significance

This framework assists neuro-oncologists by:
- Providing **transparent, explainable predictions** via SHAP and LIME visualisations
- Identifying **key genetic biomarkers** (IDH1, TP53, EGFR, ATRX) that drive prognosis
- Enabling **personalized treatment planning** through patient-level prediction explanations
- Supporting early, non-invasive prognosis assessment from clinical and molecular data

---

## Future Work

- Incorporate MRI imaging, histology, and genomics data for multimodal prediction
- Explore Transformer, GNN, and advanced ensemble architectures
- Clinical validation with real-world patient cohorts
- Develop an online decision-support tool for neuro-oncologists

---

## Authors

**Chitrakshi Surendra Rathi**
Software Engineer, Capgemini India
GenAI Team — Agentic Systems & Automation Testing
[GitHub](https://github.com/ChitrakshiRathi12) · [LinkedIn](https://linkedin.com/in/chitrakshirathi)

**Valentina Rani Basker**
Assistant Professor, St. Francis Institute of Technology, Mumbai

---

## Citation

If you use this work, please cite:

```bibtex
@article{rathi2025glioma,
  title     = {Explainable AI-based Glioma Prognosis Prediction},
  author    = {Rathi, Chitrakshi Surendra and Basker, Valentina Rani},
  journal   = {Under Review},
  year      = {2025}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
