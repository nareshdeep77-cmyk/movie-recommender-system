import difflib

from sklearn.metrics.pairwise import linear_kernel


def find_movie(movies, query):
    """Chhoti spelling galti aur lowercase bhi chalega. Index ya None."""
    query = query.strip().lower()
    for column in ("label", "title"):
        hits = movies.index[movies[column].str.lower() == query]
        if len(hits):
            return int(hits[0])
    titles = movies["title"].str.lower().tolist()
    close = difflib.get_close_matches(query, titles, n=1, cutoff=0.6)
    return titles.index(close[0]) if close else None


def recommend(model, index, n=10, quality=0.2):
    """quality: 0 = sirf similarity, 1 = sirf rating."""
    movies, vectors = model["movies"], model["vectors"]
    # Sirf ek row ka similarity; bada similarity.pkl save nahi karna padta
    sims = linear_kernel(vectors[index], vectors).ravel()

    pool = movies.assign(similarity=sims).drop(index=index)
    pool = pool[pool["similarity"] > 0].nlargest(50, "similarity")
    if pool.empty:
        return pool
    final = ((1 - quality) * pool["similarity"] / pool["similarity"].max()
             + quality * pool["score"] / 10)
    return pool.assign(final=final).nlargest(n, "final")


def reasons(source, other):
    """Batata hai ki movie kyun recommend hui."""
    out = []
    for column, title in (("director", "Director"), ("cast", "Actors"),
                          ("genres", "Genre"), ("keywords", "Theme")):
        common = [x for x in source[column] if x in other[column]]
        if common:
            out.append(f"{title}: {', '.join(common[:3])}")
    return " | ".join(out) or "Milti-julti kahani"