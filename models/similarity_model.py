import pandas as pd
from utils.data_loader import load_movies_data


df = load_movies_data()


def get_similar_movies(title: str, overlap: int = 2, top_n: int = 10):
    title = str(title).strip().lower()

    movie = df[df["title"] == title]

    if movie.empty:
        movie = df[df["title"].str.contains(title, na=False)]

    if movie.empty:
        return "movie not found -> use genres,rating"

    target_title = movie.iloc[0]["title"]
    target_genres = set(movie.iloc[0]["genres"])

    result = df.copy()

    def overlap_count(movie_genres):
        return len(set(movie_genres) & target_genres)

    result["overlap"] = result["genres"].apply(overlap_count)
    result = result[result["title"] != target_title]
    result = result[result["overlap"] >= overlap]

    result = result.sort_values(
        by=["overlap", "avg_rating"],
        ascending=[False, False]
    )

    return result.head(top_n).reset_index(drop=True)
