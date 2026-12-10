# XGBoost Learning Lab

This folder contains a small, original classification example built with the XGBoost Python API. It trains a gradient-boosted tree model on scikit-learn’s Breast Cancer Wisconsin dataset, reports held-out performance, and lists the features with the highest model importance scores.

## Run

From this directory, install the Python dependencies and run the example:

```bash
python -m pip install xgboost scikit-learn
python train_breast_cancer.py
```

The dataset is bundled with scikit-learn, so the script does not download data. The train/test split is stratified and uses a fixed random seed to make results reproducible.
