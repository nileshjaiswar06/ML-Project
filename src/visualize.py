"""Visualization helpers for score matrices and top-k lists."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_score_heatmap(scores, out_path, sample_users=200, sample_movies=200, random_seed=42):
    import numpy as np
    rng = np.random.default_rng(random_seed)
    n_users, n_movies = scores.shape
    su = rng.choice(n_users, size=min(sample_users, n_users), replace=False)
    sm = rng.choice(n_movies, size=min(sample_movies, n_movies), replace=False)
    sub = scores[np.ix_(su, sm)]
    plt.figure(figsize=(10,8))
    sns.heatmap(sub, cmap='viridis')
    plt.title('Score matrix heatmap (sampled)')
    plt.xlabel('Movie (sample)')
    plt.ylabel('User (sample)')
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_topk_for_user(topk_indices, items_df, user_idx, out_path):
    # topk_indices: 2D array users x k (movie indices)
    topk = topk_indices[user_idx]
    titles = items_df['title'].iloc[topk].values
    scores = np.arange(len(topk), 0, -1)  # placeholder ranking order
    df = pd.DataFrame({'title': titles, 'score_rank': scores})
    plt.figure(figsize=(8,4))
    sns.barplot(x='score_rank', y='title', data=df, palette='mako')
    plt.title(f'Top-{len(topk)} recommendations for user {user_idx}')
    plt.xlabel('Rank (higher is better)')
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


if __name__ == '__main__':
    print('Visualization helpers')
