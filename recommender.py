import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.DataFrame({
    "title": ["Inception", "Interstellar", "The Matrix", "Titanic", "Avatar"],
    "genres": ["sci-fi thriller", "sci-fi space", "sci-fi action", "romance drama", "sci-fi adventure"]
})

vectorizer = CountVectorizer()
matrix = vectorizer.fit_transform(movies["genres"])
similarity = cosine_similarity(matrix)

print("Movie Recommendation System")
choice = input("Enter a movie: ")

if choice in movies["title"].values:
    index = movies.index[movies["title"] == choice][0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended movies:")
    shown = 0
    for i, score in scores:
        if i != index:
            print("-", movies.iloc[i]["title"])
            shown += 1
            if shown == 3:
                break
else:
    print("Movie not found.")
