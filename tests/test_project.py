from pathlib import Path
import pandas as pd
from tourism_project.model_building.data_register import validate_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tourism_project" / "data" / "tourism.csv"

def test_dataset_schema_and_target():
    summary = validate_dataset(DATA)
    df = pd.read_csv(DATA)
    assert summary["rows"] == 4128
    assert "ProdTaken" in df.columns
    assert set(df["ProdTaken"].dropna().unique()) == {0, 1}

def test_package_files_exist():
    assert (ROOT / "tourism_project" / "model_building" / "prep.py").is_file()
    assert (ROOT / "tourism_project" / "model_building" / "train.py").is_file()
    assert (ROOT / "tourism_project" / "deployment" / "app.py").is_file()
