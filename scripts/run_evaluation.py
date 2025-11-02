"""Runner to evaluate saved score matrices across models and save comparison results and plots."""
import sys
from pathlib import Path

# ensure project root on path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from src.eval import leave_one_out, rmse_mae, precision_recall_at_k
from scipy import sparse
import matplotlib.pyplot as plt


def load_scores(processed_dir: Path):
    # load known score files if present
    files = list(processed_dir.glob('scores_*.npz'))
    models = {}
    for f in files:
        name = f.stem.replace('scores_', '')
        data = np.load(f)
        scores = data['scores']
        models[name] = scores
    return models


def evaluate_all(processed_dir='data/processed', out_dir='reports/figures'):
    p = Path(processed_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    interaction = sparse.load_npz(p / 'interaction.npz')
    train, test = leave_one_out(interaction)

    models = load_scores(p)
    rows = []
    for name, scores in models.items():
        print('Evaluating', name)
        rmse, mae = rmse_mae(scores, test)
        prec, rec, cov = precision_recall_at_k(scores, train, test, k=10)
        rows.append({'model': name, 'rmse': rmse, 'mae': mae, 'prec@10': prec, 'rec@10': rec, 'coverage': cov})

    df = pd.DataFrame(rows).sort_values('rmse')
    df.to_csv(out / 'evaluation_table.csv', index=False)

    # bar plot for RMSE and precision@10
    fig, ax = plt.subplots(1,2, figsize=(12,5))
    df.plot.bar(x='model', y='rmse', ax=ax[0], legend=False)
    ax[0].set_title('RMSE by model')
    df.plot.bar(x='model', y='prec@10', ax=ax[1], legend=False)
    ax[1].set_title('Precision@10 by model')
    plt.tight_layout()
    plt.savefig(out / 'evaluation_metrics.png')
    plt.close()

    print('Saved evaluation table and plots to', out)
    return df


if __name__ == '__main__':
    evaluate_all()
