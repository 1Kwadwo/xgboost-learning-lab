"""Train and evaluate a small XGBoost binary classifier."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def main() -> None:
    dataset = load_breast_cancer()
    features_train, features_test, labels_train, labels_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features_train, labels_train)

    predictions = model.predict(features_test)
    probabilities = model.predict_proba(features_test)[:, 1]

    print(f"Test accuracy: {accuracy_score(labels_test, predictions):.3f}")
    print(f"Test ROC AUC:  {roc_auc_score(labels_test, probabilities):.3f}")
    print("\nClassification report:")
    print(
        classification_report(
            labels_test,
            predictions,
            target_names=dataset.target_names,
            zero_division=0,
        )
    )

    top_features = np.argsort(model.feature_importances_)[::-1][:10]
    print("Top 10 features by XGBoost importance:")
    for feature_index in top_features:
        print(
            f"  {dataset.feature_names[feature_index]}: "
            f"{model.feature_importances_[feature_index]:.4f}"
        )


if __name__ == "__main__":
    main()
