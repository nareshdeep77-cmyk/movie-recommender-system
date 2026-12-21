"""Ek baar chalayein:  python build_model.py  (model.joblib banata hai)"""
import ast
import re

import joblib
import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

stemmer = PorterStemmer()


def names(text, limit=None, job=None):
    """JSON jaisi string se names nikalta hai, spaces hata kar."""
    items = ast.literal_eval(text) if isinstance(text, str) else []
    if job:
        items = [i for i in items if i.get("job") == job]
    return [i["name"] for i in items[:limit]]


def clean(words):
    return [w.replace(" ", "").lower() for w in words]


def overview_tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stemmer.stem(w) for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def make_tags(row):
    # Repeat karne se us feature ka weight badhta hai
    return (overview_tokens(row.overview)
            + clean(row.genres) * 2
            + clean(row.keywords) * 2
            + clean(row.cast) * 2
            + clean(row.director) * 3)


def main():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    # id par merge: title par merge karne se duplicate rows banti thi
    df = movies.merge(credits.drop(columns="title"), left_on="id", right_on="movie_id")
    df["overview"] = df["overview"].fillna("")  # movie drop nahi karni

    df["director"] = df["crew"].apply(names, job="Director")
    df["cast"] = df["cast"].apply(names, limit=3)
    df["genres"] = df["genres"].apply(names)
    df["keywords"] = df["keywords"].apply(names)

    year = df["release_date"].fillna("").str[:4]
    df["label"] = df["title"] + year.map(lambda y: f" ({y})" if y else "")

    # IMDb weighted rating: kam votes wali movie ko unfair fayda nahi
    mean = df["vote_average"].mean()
    m = df["vote_count"].quantile(0.60)
    v = df["vote_count"]
    df["score"] = (v * df["vote_average"] + m * mean) / (v + m).replace(0, 1)

    tags = df.apply(make_tags, axis=1)
    # Tokens pehle se saaf hain, isliye analyzer unhe waise hi leta hai
    vectors = TfidfVectorizer(analyzer=lambda t: t, max_features=20000,
                              sublinear_tf=True).fit_transform(tags)

    cols = ["id", "title", "label", "overview", "genres", "cast",
            "director", "keywords", "vote_average", "score"]
    joblib.dump({"movies": df[cols].reset_index(drop=True), "vectors": vectors},
                "model.joblib", compress=3)
    print(f"Ho gaya: {len(df)} movies")


if __name__ == "__main__":
    main()
