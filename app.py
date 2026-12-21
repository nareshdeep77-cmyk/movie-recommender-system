import os
from pathlib import Path

import joblib
import requests
import streamlit as st

from recommender import reasons, recommend

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data(ttl=86400)
def fetch_poster(movie_id, key):
    response = requests.get(f"https://api.themoviedb.org/3/movie/{movie_id}",
                            params={"api_key": key}, timeout=5)
    response.raise_for_status()  # error cache nahi hota
    path = response.json().get("poster_path")
    return f"https://image.tmdb.org/t/p/w342{path}" if path else None


def poster(movie_id, key):
    try:
        return fetch_poster(movie_id, key)
    except requests.HTTPError as error:
        code = error.response.status_code
        if code == 401:
            st.error("API key galat hai. tmdb_key.txt check kijiye.")
        else:
            st.warning(f"TMDB error {code}")
    except requests.RequestException as error:
        # URL mein key hoti hai, isliye sirf error ka type dikhate hain
        st.warning(f"TMDB se connect nahi hua ({type(error).__name__})")
    return None


def read_key():
    file = Path(__file__).with_name("tmdb_key.txt")
    if file.exists():
        return file.read_text(encoding="utf-8-sig").strip()
    return os.getenv("TMDB_API_KEY", "").strip()


model = load_model()
movies = model["movies"]
key = read_key()
if not key:
    st.info("Posters ke liye app.py ke folder mein tmdb_key.txt file banakar API key daaliye.")

st.title("🎬 Movie Recommendation System")
choice = st.selectbox("Movie chuniye ya type kijiye", movies.index,
                      format_func=lambda i: movies.at[i, "label"])
count = st.slider("Kitni recommendations?", 5, 20, 10)
quality = st.slider("Rating ko kitna importance dein?", 0.0, 0.5, 0.2)

if st.button("Recommend", type="primary"):
    source = movies.loc[choice]
    results = recommend(model, choice, count, quality)
    if results.empty:
        st.warning("Is movie jaisi koi movie nahi mili.")
    columns = st.columns(5)
    for position, (_, row) in enumerate(results.iterrows()):
        with columns[position % 5]:
            image = poster(int(row["id"]), key) if key else None
            if image:
                st.image(image)
            st.subheader(row["label"])
            st.write(f"⭐ {row['vote_average']:.1f}")
            st.caption(reasons(source, row))
            with st.expander("Kahani"):
                st.write(row["overview"] or "Jankari nahi hai")