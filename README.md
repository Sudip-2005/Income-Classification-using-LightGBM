# Income Classification using LightGBM

A supervised binary classification project that predicts whether an individual's annual income exceeds **$50,000** (`<=50K` vs. `>50K`) using the U.S. Census Bureau **Adult** dataset (`data.csv`).

## Overview
- **Dataset:** 32,561 records, 14 census features (demographic, educational, occupational, and financial).
- **Model:** LightGBM (`LGBMClassifier`) with native categorical feature handling.
- **Target:** `Income` (`<=50K` → `0`, `>50K` → `1`).

## Tech Stack
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `lightgbm`, `scikit-learn`
- **Environment:** Jupyter Notebook / Google Colab

## Workflow
1. **Data Loading & Cleaning:** Loads `data.csv`, handles missing values (`Workclass`, `Occupation`, `Country`) via mode imputation, strips whitespace, and removes duplicate rows.
2. **Exploratory Data Analysis (EDA):** Visualizes continuous distributions (`Age`, `fnlwgt`, `Capital Gain`, `Capital Loss`, `Hours per week`), categorical income breakdowns, and feature correlations.
3. **Preprocessing:** Drops the redundant `Education` text column (keeping ordered `Education-Num`), converts categorical columns to `category` dtype for LightGBM, and performs a stratified 80/20 train-test split.
4. **Baseline Modeling:** Trains a default `LGBMClassifier` and logs Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
5. **Hyperparameter Tuning:** Runs `RandomizedSearchCV` (5-fold stratified CV) followed by a focused `GridSearchCV` around the best parameter region.
6. **Evaluation:** Compares all models on the test set and plots the Confusion Matrix, ROC curves, and Feature Importances (`split` & `gain`).

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn lightgbm scikit-learn
