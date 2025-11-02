"""Preprocessing pipeline for MovieLens 100k.
Saves processed artifacts to data/processed/:
 - interaction.npz : sparse user-item rating matrix (CSR)
 - movie_features.npz : sparse movie feature matrix (CSR)
 - user_index.json : mapping user_id -> row index
 - movie_index.json : mapping movie_id -> col index
 - items_processed.csv : movie metadata with assigned indices
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import joblib

from src.data_loader import load_ml_100k


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def build_interaction_matrix(ratings: pd.DataFrame, user_map=None, movie_map=None):
    users = sorted(ratings['user_id'].unique())
    movies = sorted(ratings['movie_id'].unique())
    if user_map is None:
        user_map = {u: i for i, u in enumerate(users)}
    if movie_map is None:
        movie_map = {m: j for j, m in enumerate(movies)}

    n_users = len(user_map)
    n_movies = len(movie_map)
    rows = ratings['user_id'].map(user_map)
    cols = ratings['movie_id'].map(movie_map)
    data = ratings['rating'].astype(np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_movies))
    return mat, user_map, movie_map


def build_movie_features(items: pd.DataFrame):
    # genres: columns named genre_0 ... genre_18 (binary)
    genre_cols = [c for c in items.columns if c.startswith('genre_')]
    genre_mat = items[genre_cols].astype(np.float32).values

    # title TF-IDF
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    titles = items['title'].fillna('')
    tfidf = vectorizer.fit_transform(titles)

    # Combine genre (dense) and tfidf (sparse)
    genre_sparse = sparse.csr_matrix(genre_mat)
    movie_features = sparse.hstack([genre_sparse, tfidf], format='csr')

    return movie_features, vectorizer


def run(data_dir='data/raw/ml-100k', out_dir='data/processed'):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    ratings, items = load_ml_100k(str(data_dir))

    # Ensure movie_id and user_id are ints
    ratings['user_id'] = ratings['user_id'].astype(int)
    ratings['movie_id'] = ratings['movie_id'].astype(int)
    items['movie_id'] = items['movie_id'].astype(int)

    # Build user/item index maps using ratings (only rated movies included)
    interaction, user_map, movie_map = build_interaction_matrix(ratings)

    # Align items to movie_map ordering
    movie_idx = [mid for mid, _ in sorted(movie_map.items(), key=lambda x: x[1])]
    items_subset = items.set_index('movie_id').loc[movie_idx].reset_index()

    # Build movie features
    movie_features, tfidf_vectorizer = build_movie_features(items_subset)

    # Save artifacts
    sparse.save_npz(out_dir / 'interaction.npz', interaction)
    sparse.save_npz(out_dir / 'movie_features.npz', movie_features)
    # save index maps
    # json can't serialize numpy.int64 as dict keys reliably; convert to native ints
    user_map_serializable = {int(k): int(v) for k, v in user_map.items()}
    movie_map_serializable = {int(k): int(v) for k, v in movie_map.items()}
    with open(out_dir / 'user_index.json', 'w', encoding='utf-8') as f:
        json.dump(user_map_serializable, f)
    with open(out_dir / 'movie_index.json', 'w', encoding='utf-8') as f:
        json.dump(movie_map_serializable, f)
    # save items_subset
    items_subset.to_csv(out_dir / 'items_processed.csv', index=False)
    # save tfidf vectorizer
    joblib.dump(tfidf_vectorizer, out_dir / 'tfidf_vectorizer.joblib')

    print('Saved processed artifacts to', out_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/raw/ml-100k')
    parser.add_argument('--out_dir', default='data/processed')
    args = parser.parse_args()
    run(data_dir=args.data_dir, out_dir=args.out_dir)
