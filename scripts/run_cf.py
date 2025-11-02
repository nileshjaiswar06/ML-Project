import sys
from pathlib import Path

# ensure project root on path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.models.cf import item_based_knn, user_based_knn, svd_mf, load_processed
from src.visualize import plot_score_heatmap, plot_topk_for_user
import pandas as pd


def main():
    processed = Path('data/processed')
    figures = Path('reports/figures')
    figures.mkdir(parents=True, exist_ok=True)

    interaction, user_map, movie_map = load_processed(processed)
    items = pd.read_csv(processed / 'items_processed.csv')

    print('Running item-based kNN...')
    scores_item = item_based_knn(interaction, k=20, out_dir=processed)
    plot_score_heatmap(scores_item, figures / 'heatmap_item_knn.png')
    topk_item = __import__('numpy').load(processed / 'topk_item_knn.npz')['topk']
    plot_topk_for_user(topk_item, items, user_idx=0, out_path=figures / 'topk_item_user0.png')

    print('Running user-based kNN...')
    scores_user = user_based_knn(interaction, k=20, out_dir=processed)
    plot_score_heatmap(scores_user, figures / 'heatmap_user_knn.png')
    topk_user = __import__('numpy').load(processed / 'topk_user_knn.npz')['topk']
    plot_topk_for_user(topk_user, items, user_idx=0, out_path=figures / 'topk_user_user0.png')

    print('Running SVD matrix factorization...')
    recon = svd_mf(interaction, n_factors=50, out_dir=processed)
    plot_score_heatmap(recon, figures / 'heatmap_svd50.png')
    topk_svd = __import__('numpy').load(processed / 'topk_svd_50.npz')['topk']
    plot_topk_for_user(topk_svd, items, user_idx=0, out_path=figures / 'topk_svd_user0.png')

    print('CF + MF results saved to', figures)


if __name__ == '__main__':
    main()
