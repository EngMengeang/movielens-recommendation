"""Code shared by the notebooks: data, train/test split, profiles, recommenders and metrics."""
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize

URL = 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
FOLDER = Path(__file__).parent
TOP_N = 10          # movies recommended to each user
NEIGHBOURS = 50     # similar users used by the two nearest-neighbour methods


def load_data():
    """Return (movies, ratings), downloading MovieLens the first time."""
    data = FOLDER / 'data' / 'ml-latest-small'
    if not (data / 'ratings.csv').exists():
        archive = FOLDER / 'ml-latest-small.zip'
        subprocess.run(['curl', '-L', '--fail', '--silent', '--show-error', URL, '-o', str(archive)], check=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(FOLDER / 'data')
    return pd.read_csv(data / 'movies.csv'), pd.read_csv(data / 'ratings.csv')


def split_ratings(ratings, seed=42, share=0.2):
    """Hide `share` of each user's ratings. Return (train, test)."""
    rng = np.random.default_rng(seed)
    hidden = np.zeros(len(ratings), dtype=bool)
    for rows in ratings.groupby('userId').indices.values():
        hidden[rng.choice(rows, size=round(share * len(rows)), replace=False)] = True
    return ratings[~hidden], ratings[hidden]


def genre_rows(movies):
    """One row per (movieId, genre)."""
    rows = movies.assign(genre=movies.genres.str.split('|')).explode('genre')
    return rows.loc[rows.genre != '(no genres listed)', ['movieId', 'genre']]


def genre_averages(ratings, movies):
    """Each user's average rating per genre (empty where the user rated none)."""
    return ratings.merge(genre_rows(movies), on='movieId').groupby(['userId', 'genre']).rating.mean().unstack()


def centred_profiles(train, movies):
    """Genre averages relative to each user's own average (0 for a genre they never rated)."""
    user_mean = train.groupby('userId').rating.mean()
    filled = genre_averages(train, movies).apply(lambda column: column.fillna(user_mean))
    return filled.sub(user_mean, axis=0)  # remove how generous each user is


def prepare(train, movies):
    """Everything the recommenders need, built from training ratings only."""
    profiles = centred_profiles(train, movies)
    ratings = train.pivot(index='userId', columns='movieId', values='rating').reindex(profiles.index)
    return SimpleNamespace(
        users=profiles.index,
        movie_ids=ratings.columns.to_numpy(),
        user_mean=train.groupby('userId').rating.mean(),
        profiles=profiles,
        X=StandardScaler().fit_transform(profiles),
        liked=(ratings >= 4).to_numpy().astype(float),
        seen=ratings.notna().to_numpy(),
    )


def search_k(X, ks=range(2, 11)):
    """Fit K-means for each k. Return (models, silhouette scores)."""
    models = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X) for k in ks]
    return models, [silhouette_score(X, m.labels_) for m in models]


def best_kmeans(X):
    """The K-means model with the highest Silhouette Score."""
    models, scores = search_k(X)
    return models[int(np.argmax(scores))]


def popular_scores(d):
    return np.tile(d.liked.sum(0), (len(d.users), 1))


def cluster_scores(d, labels):
    return np.vstack([d.liked[labels == c].sum(0) for c in range(labels.max() + 1)])[labels]


def genre_neighbour_scores(d):
    """Likes of the users whose genre profiles point the same way."""
    similarity = cosine_similarity(d.X)
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, axis=1)[:, :NEIGHBOURS]
    return np.vstack([d.liked[n].sum(0) for n in nearest])


def movie_neighbour_scores(d):
    """Likes of the users who liked the same movies, closer users counting for more."""
    unit = normalize(d.liked)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, axis=1)[:, :NEIGHBOURS]
    scores = np.vstack([similarity[u, n] @ d.liked[n] for u, n in enumerate(nearest)])
    no_likes = d.liked.sum(1) == 0  # nothing to compare on, so use popularity
    scores[no_likes] = d.liked.sum(0)
    return scores


def all_scores(d, labels):
    """Scores (users x movies) for every method being compared."""
    return {
        'Most popular (baseline)': popular_scores(d),
        'K-means genre clusters': cluster_scores(d, labels),
        'Similar users by genre profile': genre_neighbour_scores(d),
        'Similar users by liked movies': movie_neighbour_scores(d),
    }


def top_n(d, scores):
    """The highest scoring movies each user has not rated."""
    scores = np.where(d.seen, -np.inf, scores)
    return d.movie_ids[np.argsort(-scores, axis=1, kind='stable')[:, :TOP_N]]


def evaluate(d, recommendations, test):
    """Precision, recall and NDCG are averaged over users with a hidden movie rated 4+."""
    relevant = test[test.rating >= 4].groupby('userId').movieId.apply(set)
    discount = 1 / np.log2(np.arange(2, TOP_N + 2))
    precision, recall, ndcg = [], [], []
    for user, recommended in zip(d.users, recommendations):
        if user not in relevant.index:
            continue
        hits = np.array([movie in relevant[user] for movie in recommended], dtype=float)
        precision.append(hits.sum() / TOP_N)
        recall.append(hits.sum() / len(relevant[user]))
        ndcg.append(hits @ discount / discount[:len(relevant[user])].sum())
    return {
        f'Precision@{TOP_N}': np.mean(precision),
        f'Recall@{TOP_N}': np.mean(recall),
        f'NDCG@{TOP_N}': np.mean(ndcg),
        'Different movies recommended': len(np.unique(recommendations)),
    }
