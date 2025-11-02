"""Collaborative filtering (user/item KNN) and matrix factorization (SVD) implementations.
Saves predicted score matrices and top-k lists to processed folder.
"""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds


def load_processed(processed_dir='data/processed'):
    p = Path(processed_dir)
    interaction = sparse.load_npz(p / 'interaction.npz')
    with open(p / 'movie_index.json', 'r', encoding='utf-8') as f:
        movie_map = json.load(f)
    with open(p / 'user_index.json', 'r', encoding='utf-8') as f:
        user_map = json.load(f)
    return interaction, user_map, movie_map


def item_based_knn(interaction: sparse.spmatrix, k=20, out_dir='data/processed'):
    # interaction: users x movies
    print('Computing item-item similarity (cosine)')
    item_users = interaction.T.tocsr()  # movies x users
    # compute cosine similarity between items (dense-ish: 1682x1682 ok)
    sim = cosine_similarity(item_users, dense_output=True)

    print('Computing predicted scores (item-based)')
    # numerator = R * sim.T  where R is users x movies, sim is movies x movies
    R = interaction.tocsr()
    numer = R.dot(sim.T)
    # denominator: for each user u and item i: sum_j |sim[i,j]| * indicator(r_{u,j} != 0)
    indicator = (R > 0).astype(float)
    denom = indicator.dot(np.abs(sim).T) + 1e-8
    scores = numer / denom

    # Save
    # scores may be sparse matrix; convert to ndarray if needed
    if hasattr(scores, 'toarray'):
        scores_arr = scores.toarray()
    else:
        scores_arr = np.array(scores)
    np.savez_compressed(Path(out_dir) / 'scores_item_knn.npz', scores=scores_arr)
    topk = np.argsort(-scores_arr, axis=1)[:, :10]
    np.savez_compressed(Path(out_dir) / 'topk_item_knn.npz', topk=topk)
    return scores_arr


def user_based_knn(interaction: sparse.spmatrix, k=20, out_dir='data/processed'):
    print('Computing user-user similarity (cosine)')
    user_items = interaction.tocsr()
    sim = cosine_similarity(user_items, dense_output=True)

    print('Computing predicted scores (user-based)')
    # numerator = sim * R  (users x users) * (users x movies) => users x movies
    numer = sim.dot(user_items.toarray())
    indicator = (user_items > 0).astype(float)
    denom = np.abs(sim).dot(indicator.toarray()) + 1e-8
    scores = numer / denom

    np.savez_compressed(Path(out_dir) / 'scores_user_knn.npz', scores=scores)
    topk = np.argsort(-scores, axis=1)[:, :10]
    np.savez_compressed(Path(out_dir) / 'topk_user_knn.npz', topk=topk)
    return scores


def svd_mf(interaction: sparse.spmatrix, n_factors=50, out_dir='data/processed'):
    print('Running SVD (matrix factorization)')
    # Convert to dense? use svds on sparse
    # center the matrix by subtracting global mean
    R = interaction.tocsr().astype(float)
    global_mean = R.data.mean() if R.data.size > 0 else 0.0
    R_centered = R.copy()
    R_centered.data = R_centered.data - global_mean

    # compute svds
    u, s, vt = svds(R_centered, k=n_factors)
    # svds returns in ascending order of singular values; reverse
    u = u[:, ::-1]
    s = s[::-1]
    vt = vt[::-1, :]

    print('Reconstructing scores')
    S = np.diag(s)
    recon = u.dot(S).dot(vt) + global_mean
    np.savez_compressed(Path(out_dir) / f'scores_svd_{n_factors}.npz', scores=recon)
    topk = np.argsort(-recon, axis=1)[:, :10]
    np.savez_compressed(Path(out_dir) / f'topk_svd_{n_factors}.npz', topk=topk)
    return recon


if __name__ == '__main__':
    inter, umap, mmap = load_processed()
    item_based_knn(inter)
    user_based_knn(inter)
    svd_mf(inter, n_factors=50)
