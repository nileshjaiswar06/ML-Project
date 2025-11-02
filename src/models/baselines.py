"""Baseline recommendation models: popularity baseline."""
from pathlib import Path
import numpy as np
import json
from scipy import sparse
import pandas as pd


def load_processed(processed_dir='data/processed'):
    p = Path(processed_dir)
    interaction = sparse.load_npz(p / 'interaction.npz')
    with open(p / 'movie_index.json', 'r', encoding='utf-8') as f:
        movie_map = json.load(f)
    with open(p / 'user_index.json', 'r', encoding='utf-8') as f:
        user_map = json.load(f)
    items = pd.read_csv(p / 'items_processed.csv')
    return interaction, user_map, movie_map, items


def popularity_baseline(processed_dir='data/processed', out_dir='data/processed'):
    interaction, user_map, movie_map, items = load_processed(processed_dir)
    # compute movie mean ratings (ignore zeros)
    interaction_coo = interaction.tocoo()
    # sum and count per movie (column)
    sums = np.array(interaction_coo.sum(axis=0)).ravel()
    counts = np.diff(interaction.tocsc().indptr)
    # avoid div by zero
    mean_ratings = np.zeros(interaction.shape[1], dtype=np.float32)
    nonzero = counts > 0
    mean_ratings[nonzero] = sums[nonzero] / counts[nonzero]

    # Build full score matrix by repeating mean across users
    n_users = interaction.shape[0]
    scores = np.tile(mean_ratings.reshape(1, -1), (n_users, 1))

    # Save
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p / 'scores_popularity.npz', scores=scores)

    # Also save top-k for each user (k=10)
    topk = np.argsort(-scores, axis=1)[:, :10]
    np.savez_compressed(out_p / 'topk_popularity.npz', topk=topk)

    return scores, items


if __name__ == '__main__':
    popularity_baseline()
