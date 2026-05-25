from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATA_PATH = Path("data/lifestyle_liver_disease.csv")
MODEL_PATH = Path("models/lifestyle_liver_model.pkl")
METRICS_PATH = Path("reports/lifestyle_metrics.json")
MODEL_CARD_PATH = Path("reports/lifestyle_model_card.md")

TARGET_COLUMN = "diagnosis"

COLUMN_RENAMES = {
    "Age": "age",
    "Gender": "gender",
    "BMI": "bmi",
    "AlcoholConsumption": "alcohol_consumption",
    "Smoking": "smoking",
    "GeneticRisk": "genetic_risk",
    "PhysicalActivity": "physical_activity",
    "Diabetes": "diabetes",
    "Hypertension": "hypertension",
    "LiverFunctionTest": "liver_function_test",
    "Diagnosis": "diagnosis",
}


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} was not found. Add Liver_disease_data.csv as data/lifestyle_liver_disease.csv first."
        )

    df = pd.read_csv(DATA_PATH).rename(columns=COLUMN_RENAMES)
    df = df.dropna(subset=[TARGET_COLUMN])

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = list(X.columns)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
        ]
    )


def model_searches(preprocessor: ColumnTransformer) -> dict[str, GridSearchCV]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            {
                "classifier__C": [0.1, 1.0, 5.0, 10.0],
                "classifier__solver": ["liblinear"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [None, 6, 10],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.03, 0.08, 0.12],
                "classifier__max_depth": [2, 3],
            },
        ),
        "SVM": (
            SVC(probability=True, class_weight="balanced", random_state=42),
            {
                "classifier__C": [0.5, 1.0, 3.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale"],
            },
        ),
    }

    searches = {}
    for name, (classifier, params) in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        searches[name] = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            scoring="f1",
            cv=cv,
            n_jobs=1,
        )

    return searches


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions), 4),
        "recall": round(recall_score(y_test, predictions), 4),
        "f1": round(f1_score(y_test, predictions), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["No liver disease", "Liver disease"],
            output_dict=True,
        ),
    }


def write_model_card(best_name: str, metrics: dict, rows: int) -> None:
    MODEL_CARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CARD_PATH.write_text(
        f"""# Lifestyle Risk Liver Disease Model Card

## Dataset

Lifestyle and health-risk liver disease dataset supplied for this project.

Rows used: {rows}

## Features

Age, gender, BMI, alcohol consumption, smoking, genetic risk, physical activity, diabetes, hypertension, and liver function test score.

## Best Model

{best_name}

## Test Metrics

- Accuracy: {metrics[best_name]["test_metrics"]["accuracy"]}
- Precision: {metrics[best_name]["test_metrics"]["precision"]}
- Recall: {metrics[best_name]["test_metrics"]["recall"]}
- F1-score: {metrics[best_name]["test_metrics"]["f1"]}
- ROC-AUC: {metrics[best_name]["test_metrics"]["roc_auc"]}

## Intended Use

College project demonstration for lifestyle and risk-factor based liver disease screening support.

## Limitation

This model is separate from the ILPD lab-test model. It should not be interpreted as a medical diagnostic system.
""",
        encoding="utf-8",
    )


def main() -> None:
    X, y = load_data()
    preprocessor = make_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    results = {}
    best_name = ""
    best_model = None
    best_test_f1 = -1.0

    for name, search in model_searches(preprocessor).items():
        print(f"Training lifestyle {name}...")
        search.fit(X_train, y_train)
        test_metrics = evaluate_model(search.best_estimator_, X_test, y_test)

        results[name] = {
            "best_cv_f1": round(float(search.best_score_), 4),
            "best_params": search.best_params_,
            "test_metrics": test_metrics,
        }

        if test_metrics["f1"] > best_test_f1:
            best_test_f1 = test_metrics["f1"]
            best_name = name
            best_model = search.best_estimator_

    if best_model is None:
        raise RuntimeError("No lifestyle model was trained.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "best_model_name": best_name,
            "feature_names": list(X.columns),
            "target_mapping": {"liver_disease": 1, "no_liver_disease": 0},
            "gender_mapping": {"0": "dataset value 0", "1": "dataset value 1"},
        },
        MODEL_PATH,
    )

    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_model_card(best_name, results, len(X))

    print("\nLifestyle model training complete")
    print(f"Best model: {best_name}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved model card: {MODEL_CARD_PATH}")
    print(json.dumps(results[best_name]["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
