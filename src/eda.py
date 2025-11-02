"""Exploratory Data Analysis utilities for MovieLens 100k.
Generates and saves figures to an output directory.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from src.data_loader import load_ml_100k


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def plot_rating_histogram(ratings, out_path):
    plt.figure(figsize=(8,4))
    sns.countplot(x='rating', data=ratings)
    plt.title('Rating distribution')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_ratings_per_user(ratings, out_path):
    counts = ratings.groupby('user_id').size()
    plt.figure(figsize=(8,4))
    sns.histplot(counts, bins=50)
    plt.title('Ratings per user')
    plt.xlabel('Number of ratings')
    plt.ylabel('Count of users')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_ratings_per_movie(ratings, items, out_path):
    counts = ratings.groupby('movie_id').size()
    top = counts.sort_values(ascending=False).head(20)
    top = top.reset_index().merge(items[['movie_id','title']], on='movie_id', how='left')
    plt.figure(figsize=(10,6))
    sns.barplot(y='title', x=0, data=top)
    plt.title('Top 20 movies by number of ratings')
    plt.xlabel('Number of ratings')
    plt.ylabel('Movie')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_sparsity_heatmap(ratings, out_path, sample_users=200, sample_movies=200, random_seed=42):
    # Create a binary user-item matrix presence and sample for visualization
    rng = np.random.default_rng(random_seed)
    users = ratings['user_id'].unique()
    movies = ratings['movie_id'].unique()
    sample_u = rng.choice(users, size=min(sample_users, len(users)), replace=False)
    sample_m = rng.choice(movies, size=min(sample_movies, len(movies)), replace=False)
    sub = ratings[ratings['user_id'].isin(sample_u) & ratings['movie_id'].isin(sample_m)]
    pivot = pd.pivot_table(sub, index='user_id', columns='movie_id', values='rating', aggfunc='size', fill_value=0)
    # Reindex to ensure full grid
    pivot = pivot.reindex(index=sample_u, columns=sample_m, fill_value=0)
    plt.figure(figsize=(8,8))
    sns.heatmap(pivot>0, cmap='Greys', cbar=False)
    plt.title('Sparsity heatmap (sampled users x movies)')
    plt.xlabel('Movie (sample)')
    plt.ylabel('User (sample)')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def generate_all(data_dir, out_dir):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    ratings, items = load_ml_100k(str(data_dir))

    # Basic stats
    n_users = ratings['user_id'].nunique()
    n_movies = ratings['movie_id'].nunique()
    n_ratings = len(ratings)
    density = n_ratings / (n_users * n_movies)
    summary = {
        'n_users': n_users,
        'n_movies': n_movies,
        'n_ratings': n_ratings,
        'density': density,
    }
    print('Summary:', summary)
    # Save summary to CSV
    pd.Series(summary).to_csv(out_dir / 'summary.csv')

    # Plots
    plot_rating_histogram(ratings, out_dir / 'rating_distribution.png')
    plot_ratings_per_user(ratings, out_dir / 'ratings_per_user.png')
    plot_ratings_per_movie(ratings, items, out_dir / 'top20_movies_by_ratings.png')
    plot_sparsity_heatmap(ratings, out_dir / 'sparsity_heatmap.png')

    print('Saved figures to', out_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--out_dir', default='reports/figures')
    args = parser.parse_args()
    generate_all(args.data_dir, args.out_dir)
