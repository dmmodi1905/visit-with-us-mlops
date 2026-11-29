"""Clean the dataset and create reproducible, stratified train/test splits."""
from pathlib import Path
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "tourism_project" / "data" / "tourism.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts"
TARGET = "ProdTaken"
DROP_COLUMNS = ["CustomerID", "Unnamed: 0"]

def prepare_data(input_path=DEFAULT_DATA_PATH, output_dir=DEFAULT_OUTPUT_DIR,
                 test_size=0.20, random_state=42):
    input_path = Path(input_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")
    df = pd.read_csv(input_path).drop_duplicates().copy()
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")
    df = df.dropna(subset=[TARGET])
    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("ProdTaken must be encoded as 0 and 1.")
    X = df.drop(columns=[TARGET] + [c for c in DROP_COLUMNS if c in df.columns])
    if X.empty:
        raise ValueError("No feature columns remain after cleaning.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(output_dir / "Xtrain.csv", index=False)
    X_test.to_csv(output_dir / "Xtest.csv", index=False)
    y_train.to_frame(name=TARGET).to_csv(output_dir / "ytrain.csv", index=False)
    y_test.to_frame(name=TARGET).to_csv(output_dir / "ytest.csv", index=False)
    print(f"Rows after cleaning: {len(df):,}")
    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print(f"Features: {X.shape[1]} | Removed: {[c for c in DROP_COLUMNS if c in df.columns]}")
    print("Train target distribution:", y_train.value_counts(normalize=True).sort_index().round(3).to_dict())
    print("Saved split files to:", output_dir)
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    prepare_data(args.input, args.output)
