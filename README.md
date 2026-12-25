# Skin Lesion Classification: Explainable AI & Data Leakage Audit

A research project investigating the reliability and interpretability of deep learning models for six-class skin lesion image classification using **VGG16** and four Explainable AI (XAI) techniques: Grad-CAM, LIME, SHAP and Layer-wise Relevance Propagation (LRP).

## Overview

Deep learning models can achieve high classification accuracy while relying on misleading visual patterns or duplicated images rather than meaningful features.

This project investigates two key questions:

1. How much does classification performance change when near-duplicate data leakage is controlled?
2. How do different XAI methods compare in terms of faithfulness, robustness, computational cost and agreement?

The study combines duplicate detection, group-aware dataset splitting, deep learning classification and quantitative explainability evaluation.

## Dataset

**Skin Lesion Dataset Using Segmentation**

- Source: [Kaggle Dataset](https://www.kaggle.com/datasets/devdope/skin-lesion-dataset-using-segmentation)
- Original images: 73,194
- Classes: 6

**Classification categories:**
- Herpes
- Lupus
- Melanoma
- Monkeypox
- Sarampion
- Sarna

The original dataset contained substantial near-duplicate overlap between training, validation and test partitions.

## Methodology

### 1. Data Leakage Audit
- Perceptual hashing using a 64-bit DCT-based hash.
- Flip- and rotation-invariant duplicate detection.
- Hamming distance threshold of four bits.
- Removal of label-conflicting duplicate groups.
- Group-aware 70/15/15 dataset splitting.

The audit identified that 89.7% of images belonged to multi-image duplicate groups.

### 2. Deep Learning Classification

A fine-tuned VGG16 model pretrained on ImageNet was used.

- Input resolution: 224 × 224
- Optimizer: AdamW
- Learning rate: 0.0001
- Batch size: 32
- Data augmentation: flips, rotations and colour jitter
- Early stopping and validation macro-F1 checkpoint selection

### 3. Explainable AI Techniques

Four explanation methods were evaluated against a random-map baseline.

| Method | Purpose |
|---|---|
| Grad-CAM | Gradient-based visual explanations |
| LIME | Superpixel-based local explanations |
| GradientSHAP | Gradient-based feature attribution |
| LRP | Layer-wise relevance propagation |

### 4. Quantitative Evaluation

The explainers were compared using:

- Deletion and insertion AUC
- Top-k confidence drop
- Noise robustness
- Runtime per explanation
- Intersection over Union (IoU)
- Paired statistical significance tests with Holm correction

## Results

### Classification Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 97.34% |
| Macro F1-score | 0.9729 |
| 95% Confidence Interval | 0.966–0.979 |
| Test Samples | 2,297 |
| Duplicate-group images | 89.7% |

### Explainability Comparison

| Method | Deletion AUC ↓ | Insertion AUC ↑ | Runtime |
|---|---:|---:|---:|
| Grad-CAM | 0.384 | 0.536 | 0.019 s |
| LIME | 0.292 | **0.797** | 14.378 s |
| SHAP | **0.281** | 0.462 | 17.389 s |
| LRP | 0.292 | 0.452 | 0.053 s |

**Key findings:**

- All four explainers outperformed the random baseline on deletion AUC.
- LIME was the only method to outperform the random baseline on insertion AUC.
- Grad-CAM was the fastest method.
- Grad-CAM and LIME showed the strongest noise robustness.
- No single explanation method dominated across all evaluation criteria.

## Visual Results

The following visualizations illustrate the experimental findings.

### 1. Classification Performance

![Confusion Matrix](results/confusion_matrix.png)

### 2. Explanation Faithfulness

![Deletion and Insertion Curves](results/deletion_insertion_curves.png)

### 3. Explainability Comparison

![XAI Comparison](results/xai_comparison.png)

*Add the corresponding notebook output images to the results/ directory.*

## Limitations

- Experiments were conducted using one dataset, one model architecture and one random seed.
- Dataset labels were not independently verified by dermatologists.
- No external test dataset was used.
- Near-duplicate detection may miss certain transformations and image variations.
- Model-randomization sanity checks were not performed.
- Explanation methods were not exhaustively evaluated across different hyperparameter configurations.
- No clinician-annotated lesion masks were available for localization evaluation.

**This research is an experimental study of classification and explainability, not a clinically validated diagnostic system.**

## How to Run

### Requirements

- Python 3.13
- PyTorch
- CUDA-enabled GPU recommended
- Jupyter Notebook or Kaggle

### Setup

1. Clone this repository:

   ```bash
   git clone https://github.com/Savn-says/skin-lesion-xai-audit.git
   cd skin-lesion-xai-audit
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/devdope/skin-lesion-dataset-using-segmentation).

4. Configure the dataset path in the notebook.

5. Open `xai-research-pipeline.ipynb` in Jupyter Notebook or Kaggle.

6. Run the notebook cells sequentially.

## Repository Structure

```text
skin-lesion-xai-audit/
│
├── README.md
├── xai-research-pipeline.ipynb
├── requirements.txt
├── .gitignore
│
└── results/
    ├── confusion_matrix.png
    ├── deletion_insertion_curves.png
    └── xai_comparison.png
```

## Research Contribution

This project provides a leakage-aware evaluation pipeline for skin lesion image classification and a quantitative comparison of four explainability techniques under a common experimental protocol.

The findings highlight why classification accuracy alone is insufficient for evaluating deep learning models in medical imaging.

---

**Research Area:** Explainable Artificial Intelligence · Deep Learning · Medical Image Analysis · Model Interpretability · Data Leakage Detection

**Framework:** PyTorch | VGG16 | Captum | LIME | SHAP

## Publication Status

<badge>Accepted – ICMLANT 2026</badge>

**Conference:** 2026 IEEE International Conference on Machine Learning and Applied Network Technologies (ICMLANT 2026).

**Paper Title:** *Auditing Deep Skin-Lesion Classifiers: A Quantitative Comparison of Grad-CAM, LIME, SHAP and LRP with Shortcut-Learning and Data-Leakage Diagnostics.*

The paper has been accepted for presentation at ICMLANT 2026. The conference proceedings are to be submitted to the **IEEE Xplore Digital Library**.

Conference Website: https://icmlant.com/
