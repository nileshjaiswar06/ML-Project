"""Basic data loader for MovieLens datasets.
Provides functions to read ml-100k format into pandas DataFrames.
"""
from pathlib import Path
import pandas as pd


def load_ml_100k(base_path):
    base = Path(base_path)
    u_data = base / 'u.data'
    u_item = base / 'u.item'
    # ratings: user id | item id | rating | timestamp
    ratings = pd.read_csv(u_data, sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'], engine='python')
    # items: movie id | movie title | release date | video release date | IMDb URL | genres (19 cols)
    item_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url'] + [f'genre_{i}' for i in range(19)]
    items = pd.read_csv(u_item, sep='|', names=item_cols, encoding='latin-1', engine='python')
    return ratings, items


def load_ml_1m(base_path):
    # placeholder for 1M loader
    raise NotImplementedError("ml-1m loader not implemented yet")
