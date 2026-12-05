from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUTPUT_PATH = BASE_DIR / "data" / "graph" / "roles.csv"


def preprocess_roles():
    df = pd.read_csv(RAW_DATA_PATH)

    df = df[["Department", "JobRole"]]
    df.drop_duplicates(inplace=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Roles dataset saved to: {OUTPUT_PATH}")
    print(f"Unique department-role combinations: {len(df)}")


if __name__ == "__main__":
    preprocess_roles()
