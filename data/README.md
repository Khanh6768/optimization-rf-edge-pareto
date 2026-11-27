# Dataset Provenance & Usage

- **Dataset Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** UCI Machine Learning Repository (Wolberg, W., Mangasarian, O., Street, N., & Street, W., 1995), distributed via `scikit-learn` (`sklearn.datasets.load_breast_cancer`).
- **License / Privacy:** Public benchmark dataset (CC BY 4.0); contains only anonymized numeric cytological features with zero PII.
- **Size:** 569 samples, 30 numerical features, 2 classes (212 Malignant, 357 Benign).
- **Splitting Protocol:** Stratified 60% Train (341) / 20% Validation (114) / 20% Test (114) with fixed `random_state=42`. The test set is strictly held out during all hyperparameter optimization trials to prevent data leakage.
