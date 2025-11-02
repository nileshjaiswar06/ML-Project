"""Evaluation utilities for recommender models.
Provides train/test split (leave-one-out), RMSE/MAE calculation, precision@k, recall@k, and coverage.
"""
from pathlib import Path
import numpy as np
import random
from scipy import sparse
import math


def leave_one_out(interaction: sparse.spmatrix, seed=42):
    """For each user with at least 2 ratings, hold out one random rating.
    Returns train (csr) and test dict mapping user -> held_movie and rating.
    """
    rng = random.Random(seed)
    R = interaction.tocoo()
    # build dict of user -> list of (movie, rating)
    user_ratings = {}
    for u, m, r in zip(R.row, R.col, R.data):
        user_ratings.setdefault(u, []).append((m, r))

    train_rows = []
    train_cols = []
    train_data = []
    test = {}

    for u, items in user_ratings.items():
        if len(items) == 0:
            continue
        if len(items) == 1:
            # keep the only rating in train
            m, r = items[0]
            train_rows.append(u); train_cols.append(m); train_data.append(r)
        else:
            held = rng.choice(items)
            # put the held one into test, rest into train
            test[u] = held  # (movie, rating)
            for m, r in items:
                if (m, r) == held:
                    continue
                train_rows.append(u); train_cols.append(m); train_data.append(r)

    n_users, n_items = interaction.shape
    train = sparse.csr_matrix((train_data, (train_rows, train_cols)), shape=(n_users, n_items))
    return train, test


def rmse_mae(scores, test_dict):
    """Compute RMSE and MAE given full score matrix (ndarray) and test dict user->(item,rating)."""
    se = 0.0
    ae = 0.0
    n = 0
    for u, (m, true_r) in test_dict.items():
        pred = float(scores[u, m])
        se += (pred - true_r) ** 2
        ae += abs(pred - true_r)
        n += 1
    if n == 0:
        return math.nan, math.nan
    rmse = math.sqrt(se / n)
    mae = ae / n
    return rmse, mae


def precision_recall_at_k(scores, train, test_dict, k=10):
    """Compute precision@k and recall@k using leave-one-out style test_dict.
    For each user with a held-out item, we compute top-k from scores excluding items in train.
    Precision@k is hit rate (1 if held-out in top-k else 0). Recall@k equals precision here for single-item test.
    Also compute coverage: fraction of unique items recommended across users' top-k.
    """
    n_users = scores.shape[0]
    hits = 0
    total = 0
    recommended_items = set()

    # compute mask of train items per user
    train_csr = train.tocsr()

    for u, (m_true, _) in test_dict.items():
        # items to exclude
        train_items = set(train_csr.indices[train_csr.indptr[u]:train_csr.indptr[u+1]])
        # get top-k indices from scores[u] excluding train_items
        user_scores = scores[u]
        ranked = np.argsort(-user_scores)
        topk = []
        for idx in ranked:
            if idx in train_items:
                continue
            topk.append(idx)
            if len(topk) >= k:
                break
        if m_true in topk:
            hits += 1
        total += 1
        for it in topk:
            recommended_items.add(int(it))

    precision_at_k = hits / total if total > 0 else math.nan
    recall_at_k = precision_at_k  # single held-out -> same
    coverage = len(recommended_items) / scores.shape[1]
    return precision_at_k, recall_at_k, coverage
