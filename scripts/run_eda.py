"""Runner script to perform EDA and save figures."""
import sys
from pathlib import Path

# Ensure project root is on path so `src` package imports work when running scripts
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.eda import generate_all
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/raw/ml-100k')
    parser.add_argument('--out_dir', default='reports/figures')
    args = parser.parse_args()
    generate_all(args.data_dir, args.out_dir)


if __name__ == '__main__':
    main()
