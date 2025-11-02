"""Runner to compute baselines and content-based scores and save visualizations."""
import sys
from pathlib import Path

# Ensure project root on path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.models.baselines import popularity_baseline
from src.models.content_based import run as content_run
from src.visualize import plot_score_heatmap, plot_topk_for_user
import numpy as np
import pandas as pd


def main():
    processed = Path('data/processed')
    out_fig = Path('reports/figures')
    out_fig.mkdir(parents=True, exist_ok=True)

    # Popularity baseline
    print('Running popularity baseline...')
    pop_scores, items = popularity_baseline(processed_dir=processed, out_dir=processed)
    # pop_scores may be ndarray
    if isinstance(pop_scores, np.ndarray):
        plot_score_heatmap(pop_scores, out_fig / 'heatmap_popularity.png')
        # load topk saved file
        topk = np.load(processed / 'topk_popularity.npz')['topk']
        plot_topk_for_user(topk, items, user_idx=0, out_path=out_fig / 'topk_popularity_user0.png')

    # Content-based
    print('Running content-based model...')
    content_scores = content_run(processed_dir=processed, out_dir=processed)
    # content_scores returned as dense ndarray
    plot_score_heatmap(content_scores, out_fig / 'heatmap_content.png')
    topk_c = np.load(processed / 'topk_content.npz')['topk']
    # need items df ordered same as movie index; items_processed.csv exists
    items_df = pd.read_csv(processed / 'items_processed.csv')
    plot_topk_for_user(topk_c, items_df, user_idx=0, out_path=out_fig / 'topk_content_user0.png')

    print('Baseline and content-based scores + visualizations saved to', out_fig)


if __name__ == '__main__':
    main()
