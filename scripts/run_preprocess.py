import sys
from pathlib import Path

# Ensure project root is on path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.preprocess import run

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/raw/ml-100k')
    parser.add_argument('--out_dir', default='data/processed')
    args = parser.parse_args()
    run(data_dir=args.data_dir, out_dir=args.out_dir)
