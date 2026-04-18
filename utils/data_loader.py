import ast
from pathlib import Path
import pandas as pd


def get_data_path() -> Path:
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "data" / "recommandation_system_data" / "final_movies.csv"


def load_movies_data() -> pd.DataFrame:
    csv_path = get_data_path()
    df = pd.read_csv(csv_path)

    df["title"] = df["title"].astype(str).str.strip().str.lower()
    df["avg_rating"] = pd.to_numeric(df["avg_rating"], errors="coerce").round(2)

    def parse_genres(x):
        if pd.isna(x):
            return []

        if isinstance(x, list):
            return [str(i).strip().lower() for i in x if str(i).strip()]

        x = str(x).strip()

        try:
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                return [str(i).strip().lower() for i in parsed if str(i).strip()]
        except Exception:
            pass

        return []

    df["genres"] = df["genres"].apply(parse_genres)

    return df