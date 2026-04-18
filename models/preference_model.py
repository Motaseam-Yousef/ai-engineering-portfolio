import pandas as pd
from utils.data_loader import load_movies_data

df = load_movies_data()


def get_movies_by_preferences(user_genres_text: str, min_rating: float = 0.0, overlap: int = 2, top_n: int = 10):
    user_genres = [
        g.strip().lower()
        for g in user_genres_text.split(",")
        if g.strip()
    ]

    user_genres_set = set(user_genres)

    result = df[df["avg_rating"] >= min_rating].copy()

    def overlap_count(movie_genres):
        return len(set(movie_genres) & user_genres_set)

    result["overlap"] = result["genres"].apply(overlap_count)
    result = result[result["overlap"] >= overlap]

    result = result.sort_values(
        by=["overlap", "avg_rating"],
        ascending=[False, False]
    )

    return result.head(top_n).reset_index(drop=True)