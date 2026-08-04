Sensorimotor vs. Ideomotor Piano Learning Classifier

**Course:** AP Research
**Year:** Senior Year 2025-26

## Description

A supervised machine learning classifier that distinguishes sensorimotor learning from ideomotor learning in adult piano practice sessions. Because ground-truth learning mode labels do not exist in the wild, the project applies Theory-Guided Proxy Mapping (TGPM) — a labeling strategy derived from motor learning theory — to assign labels before training. A Random Forest and Logistic Regression model are both evaluated; the Random Forest achieves 98% test accuracy with a ROC-AUC of 1.00.

This code was written to support the AP Research paper: *"Can we classify sensorimotor and ideomotor learning modes in adult piano practice using supervised machine learning?"*

## Files

| File | Purpose |
|---|---|
| `sensorimotor_vs_ideomotor.py` | Full pipeline: data loading, TGPM labeling, model training, evaluation, and visualization |

## Required Datasets

Download from Kaggle and place in the working directory:

| File | Source |
|---|---|
| `music_education_dataset.csv` | [ziya07/music-education-performance-data](https://www.kaggle.com/datasets/ziya07/music-education-performance-data) |
| `personalized_piano_learning_dataset.csv` | [ziya07/personalized-piano-learning-dataset](https://www.kaggle.com/datasets/ziya07/personalized-piano-learning-dataset) |
| `piano_practice_dataset.csv` | [programmer3/piano-practice-performance-data](https://www.kaggle.com/datasets/programmer3/piano-practice-performance-data) |

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

```bash
python sensorimotor_vs_ideomotor.py
```

## Pipeline Overview

1. **Feature extraction** — Keyword matching maps heterogeneous column names across three datasets onto a unified schema: `accuracy`, `timing_error`, `pitch_error`, `repetitions`, `pauses`, `session_time`, `physiology`
2. **TGPM labeling** — Z-score based composite scores assign provisional sensorimotor (0) or ideomotor (1) labels using a median split
3. **Preprocessing** — Median imputation + StandardScaler via sklearn Pipeline
4. **Modeling** — Random Forest (300 estimators, max depth 8) and Logistic Regression, both evaluated with 5-fold stratified cross-validation
5. **Visualization** — KDE feature distributions, pairplot, feature importance bar chart, ROC curve, and confusion matrix heatmap

## Key Results

| Model | CV AUC | Test AUC | Test Accuracy |
|---|---|---|---|
| Random Forest | ~1.00 | 1.00 | 98% |
|---|---|---|---|

![](roc_curve.png)
![](confusion_matrix.png)

Top features by importance: `pitch_error` (~0.6), `session_time`, `timing_error`, `accuracy`, `physiology` as shown below:

![](forest_feature_importance.png)

## Background

Sensorimotor learning is characterized by conscious error correction, high pitch/timing error, and frequent repetitions. Ideomotor learning reflects subconscious execution, longer sessions, and low reactive variability. The TGPM operationalizes these theoretical constructs as measurable behavioral signatures without requiring manual annotation.

For full methodology and literature review, see the accompanying research paper "Final Academic Paper Dhruv.docx".
