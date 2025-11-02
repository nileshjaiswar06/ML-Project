"""Content-based recommendation: build user profiles from rated movies and compute scores via item features."""
from pathlib import Path
import numpy as np
import json
from scipy import sparse
import joblib


def load_processed(processed_dir='data/processed'):
    p = Path(processed_dir)
    interaction = sparse.load_npz(p / 'interaction.npz')
    movie_features = sparse.load_npz(p / 'movie_features.npz')
    with open(p / 'movie_index.json', 'r', encoding='utf-8') as f:
        movie_map = json.load(f)
    with open(p / 'user_index.json', 'r', encoding='utf-8') as f:
        user_map = json.load(f)
    vectorizer = joblib.load(p / 'tfidf_vectorizer.joblib')
    return interaction, movie_features, user_map, movie_map, vectorizer


def compute_user_profiles(interaction: sparse.spmatrix, movie_features: sparse.spmatrix):
    # interaction: users x movies, movie_features: movies x features
    # We'll compute weighted sum of movie_features per user using ratings as weights
    # Convert movie_features to csr (movies x features)
    mf = movie_features.tocsr()
    # Use multiplication: user_profiles = interaction * mf  (users x features)
    user_profiles = interaction.dot(mf)
    # normalize by total rating per user to get average
    ratings_sum = np.array(interaction.sum(axis=1)).ravel()
    nonzero = ratings_sum > 0
    # avoid divide by zero: keep zeros for cold users
    for i in range(user_profiles.shape[0]):
        if nonzero[i]:
            user_profiles.data[user_profiles.indptr[i]:user_profiles.indptr[i+1]] /= ratings_sum[i]
    return user_profiles


def scores_from_profiles(user_profiles: sparse.spmatrix, movie_features: sparse.spmatrix):
    # user_profiles: users x features, movie_features: movies x features
    # compute scores = user_profiles * movie_features.T
    # movie_features is movies x features; convert to csr
    mf = movie_features.tocsr()
    # Convert user_profiles to csr if not
    up = user_profiles.tocsr()
    scores = up.dot(mf.T)
    return scores


def run(processed_dir='data/processed', out_dir='data/processed'):
    interaction, movie_features, user_map, movie_map, vectorizer = load_processed(processed_dir)
    print('Computing user profiles...')
    user_profiles = compute_user_profiles(interaction, movie_features)
    print('Computing scores...')
    scores = scores_from_profiles(user_profiles, movie_features)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    # Save dense scores as compressed npz (may be large but ok for 100k)
    # Convert sparse matrix to dense array for interoperability
    scores_dense = scores.toarray()
    np.savez_compressed(out_p / 'scores_content.npz', scores=scores_dense)
    # top-k indices
    topk = np.argsort(-scores_dense, axis=1)[:, :10]
    np.savez_compressed(out_p / 'topk_content.npz', topk=topk)
    print('Saved content-based scores to', out_p)
    return scores_dense


if __name__ == '__main__':
    run()
