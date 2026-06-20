import streamlit as st
import pickle
import os
import requests

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
movies_path = os.path.join(BASE_DIR, "movies.pkl")
similarity_path = os.path.join(BASE_DIR, "similarity.pkl")

# -----------------------------
# Load movies
# -----------------------------
movies = pickle.load(open(movies_path, "rb"))

# -----------------------------
# Load similarity (now a small top-k dict, not a full NxN matrix,
# so it's small enough to commit straight to GitHub)
# -----------------------------
@st.cache_resource
def load_similarity():
    return pickle.load(open(similarity_path, "rb"))

similarity = load_similarity()

# -----------------------------
# TMDB API KEY
# -----------------------------
API_KEY = "799827beb9851789de42414cfa1542c8"

# -----------------------------
# Poster fetch function
# -----------------------------
@st.cache_data
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
        response = requests.get(url, timeout=5)

        if response.status_code != 200:
            return "https://placehold.co/300x450?text=Not+Found"

        data = response.json()
        poster_path = data.get("poster_path")

        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path
        else:
            return "https://placehold.co/300x450?text=No+Poster"

    except Exception:
        return "https://placehold.co/300x450?text=Error"

# -----------------------------
# Recommendation function
# -----------------------------
def recommend(movie):
    try:
        movie_index = movies[movies['title'] == movie].index[0]

        # similarity[movie_index] is a list of (idx, score) tuples,
        # already sorted and limited to top-k, since this came from
        # the top-k dict built in recommender.py
        movie_list = similarity[movie_index][:5]

        recommended_movies = []
        recommended_posters = []

        for i in movie_list:
            idx = i[0]
            movie_id = movies.iloc[idx].movie_id
            recommended_movies.append(movies.iloc[idx].title)
            recommended_posters.append(fetch_poster(movie_id))

        return recommended_movies, recommended_posters

    except Exception as e:
        st.error(f"Recommendation Error: {e}")
        return [], []

# -----------------------------
# UI
# -----------------------------
st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie",
    movies['title'].values
)

if st.button("Recommend"):
    names, posters = recommend(selected_movie)

    if names:
        st.subheader("Recommended Movies")

        cols = st.columns(5)

        for i in range(len(names)):
            with cols[i]:
                st.text(names[i])
                st.image(posters[i])
    else:
        st.warning("No recommendations found.")