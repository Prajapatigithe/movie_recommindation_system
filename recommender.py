import numpy as np
import pandas as pd
import ast
import pickle

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer

movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

merged_df = movies.merge(credits, on='title')

final_data = merged_df[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

final_data.dropna(inplace=True)

def convert(obj):
    return [i['name'] for i in ast.literal_eval(obj)]

def fetch_director(obj):
    return [i['name'] for i in ast.literal_eval(obj) if i['job'] == 'Director']

def convert_cast(obj):
    return [i['name'] for i in ast.literal_eval(obj)]

final_data['genres'] = final_data['genres'].apply(convert)
final_data['keywords'] = final_data['keywords'].apply(convert)
final_data['cast'] = final_data['cast'].apply(convert_cast)
final_data['crew'] = final_data['crew'].apply(fetch_director)

final_data['overview'] = final_data['overview'].apply(lambda x: x.split())

final_data['genres'] = final_data['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
final_data['keywords'] = final_data['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
final_data['cast'] = final_data['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
final_data['crew'] = final_data['crew'].apply(lambda x: [i.replace(" ", "") for i in x])

final_data['tags'] = (
    final_data['overview'] +
    final_data['genres'] +
    final_data['keywords'] +
    final_data['cast'] +
    final_data['crew']
)

new_df = final_data[['movie_id', 'title', 'tags']].copy()

new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
new_df['tags'] = new_df['tags'].str.lower()

ps = PorterStemmer()

def stem(text):
    return " ".join([ps.stem(word) for word in text.split()])

new_df['tags'] = new_df['tags'].apply(stem)

cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(new_df['tags']).toarray()

similarity = cosine_similarity(vectors)

def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    for i in movies_list:
        print(new_df.iloc[i[0]].title)

recommend('Batman Begins')

TOP_K = 20

top_k_similarity = {}
for i in range(similarity.shape[0]):
    scored = sorted(
        list(enumerate(similarity[i])),
        reverse=True,
        key=lambda x: x[1]
    )[1:TOP_K + 1] 
    top_k_similarity[i] = scored  

pickle.dump(new_df, open('movies.pkl', 'wb'))
pickle.dump(top_k_similarity, open('similarity.pkl', 'wb'))

print(new_df['title'].values)
print(f"Done. similarity.pkl now stores only top-{TOP_K} neighbors per movie (should be just a few MB).")