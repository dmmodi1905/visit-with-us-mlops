"""Tune models, evaluate the holdout set, log MLflow runs, and save the best model."""
from pathlib import Path
import argparse
import json
import warnings
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "tourism_project" / "deployment"
DEFAULT_TRACKING_DIR = PROJECT_ROOT / "mlruns"


def train_model(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR,
                tracking_dir=DEFAULT_TRACKING_DIR):
    data_dir, output_dir, tracking_dir = map(lambda p: Path(p).expanduser().resolve(),
                                              (data_dir, output_dir, tracking_dir))
    required = ["Xtrain.csv", "Xtest.csv", "ytrain.csv", "ytest.csv"]
    absent = [name for name in required if not (data_dir / name).is_file()]
    if absent:
        raise FileNotFoundError(f"Missing train/test files in {data_dir}: {absent}. Run prep.py first.")
    X_train, X_test = pd.read_csv(data_dir / "Xtrain.csv"), pd.read_csv(data_dir / "Xtest.csv")
    y_train = pd.read_csv(data_dir / "ytrain.csv").iloc[:, 0].astype(int)
    y_test = pd.read_csv(data_dir / "ytest.csv").iloc[:, 0].astype(int)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns do not match.")
    if y_train.nunique() < 2:
        raise ValueError("Training target must contain both classes.")

    numeric = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical = X_train.select_dtypes(exclude=["number"]).columns.tolist()
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scaler", StandardScaler())])
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        transformers.append(("cat", categorical_pipe, categorical))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    base_pipeline = Pipeline([("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1))])
    param_grid = [
        {"classifier": [RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)],
         "classifier__n_estimators": [150, 250], "classifier__max_depth": [None, 12],
         "classifier__min_samples_leaf": [1, 3]},
        {"classifier": [GradientBoostingClassifier(random_state=42)],
         "classifier__n_estimators": [100, 150], "classifier__learning_rate": [0.05, 0.1],
         "classifier__max_depth": [2, 3]},
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(base_pipeline, param_grid, scoring="f1", cv=cv,
                          n_jobs=-1, refit=True, verbose=0, error_score="raise")
    search.fit(X_train, y_train)
    best = search.best_estimator_
    predictions = best.predict(X_test)
    probabilities = best.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "cv_best_f1": float(search.best_score_),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    joblib.dump(best, model_path)
    metadata = {"model_name": type(best.named_steps["classifier"]).__name__,
        "best_params": search.best_params_, "metrics": metrics,
        "features": X_train.columns.tolist(), "target": "ProdTaken", "random_state": 42}
    metrics_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    # MLflow tracking is mandatory in the project requirements; if unavailable locally,
    # model training still completes and emits a clear warning for the notebook user.
    try:
        import mlflow
        import mlflow.sklearn
        tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_dir.as_uri())
        mlflow.set_experiment("visit-with-us-wellness-tourism")
        with mlflow.start_run(run_name=metadata["model_name"]):
            mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(metrics_path))
            mlflow.sklearn.log_model(best, artifact_path="model")
        print("MLflow tracking completed:", tracking_dir)
    except ImportError:
        print("WARNING: MLflow is not installed in this environment. Install requirements.txt and rerun to enable tracking.")

    print("Best model:", metadata["model_name"])
    print("Best CV F1:", round(search.best_score_, 4))
    print("Best parameters:", json.dumps(search.best_params_, indent=2, default=str))
    print("Test metrics:", json.dumps(metrics, indent=2))
    print("Classification report:\n", classification_report(y_test, predictions, zero_division=0))
    print("Saved model:", model_path)
    return best, metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--tracking-dir", default=str(DEFAULT_TRACKING_DIR))
    args = parser.parse_args()
    train_model(args.data_dir, args.output_dir, args.tracking_dir)
