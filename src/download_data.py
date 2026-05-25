from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "indian_liver_patient.csv"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/225/ilpd+indian+liver+patient+dataset.zip"
COLUMNS = [
    "age",
    "gender",
    "total_bilirubin",
    "direct_bilirubin",
    "alkaline_phosphotase",
    "alamine_aminotransferase",
    "aspartate_aminotransferase",
    "total_proteins",
    "albumin",
    "albumin_globulin_ratio",
    "target",
]


def download_from_ucimlrepo() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=225)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()
    df = pd.concat([features, target], axis=1)
    df.columns = COLUMNS
    return df


def download_from_zip_url() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "ilpd.zip"

    with urlopen(UCI_ZIP_URL, timeout=30) as response:
        zip_path.write_bytes(response.read())

    with zipfile.ZipFile(zip_path) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("The UCI archive did not contain a CSV file.")

        with archive.open(csv_names[0]) as csv_file:
            df = pd.read_csv(csv_file, header=None)

    df.columns = COLUMNS
    return df


def normalize_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["target"] = df["target"].replace({1: 1, 2: 0, "1": 1, "2": 0})
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        df = download_from_ucimlrepo()
        source = "ucimlrepo"
    except Exception as first_error:
        try:
            df = download_from_zip_url()
            source = "UCI ZIP download"
        except Exception as second_error:
            raise RuntimeError(
                "Could not download the ILPD dataset. Check your internet connection, "
                "or manually place indian_liver_patient.csv in the data folder."
            ) from second_error

    df = normalize_target(df)
    df.to_csv(DATA_PATH, index=False)

    print(f"Downloaded ILPD dataset from {source}")
    print(f"Saved: {DATA_PATH}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(df["target"].value_counts().rename(index={1: "liver_disease", 0: "no_liver_disease"}))


if __name__ == "__main__":
    main()
