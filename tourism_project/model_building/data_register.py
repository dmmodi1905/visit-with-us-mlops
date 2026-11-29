"""Validate the source tourism dataset before downstream ML jobs."""
from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "tourism_project" / "data" / "tourism.csv"
TARGET = "ProdTaken"
EXPECTED_COLUMNS = {
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
}

def validate_dataset(path=DEFAULT_DATA_PATH) -> dict:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Dataset is empty.")
    missing = sorted(EXPECTED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("Target column ProdTaken contains missing values.")
    values = set(pd.to_numeric(df[TARGET], errors="coerce").dropna().unique())
    if not values.issubset({0, 1}) or len(values) != 2:
        raise ValueError(f"ProdTaken must contain both binary classes 0 and 1; found {values}")
    summary = {
        "file": str(path), "rows": int(df.shape[0]), "columns": int(df.shape[1]),
        "required_columns": len(EXPECTED_COLUMNS),
        "extra_columns": sorted(set(df.columns) - EXPECTED_COLUMNS),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
    }
    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    validate_dataset()
