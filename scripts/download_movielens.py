"""Small script to download MovieLens datasets (ml-100k or ml-1m).
Usage:
    python scripts/download_movielens.py --dataset ml-100k --out_dir data/raw
"""
import argparse
import os
import requests
import zipfile
from pathlib import Path


DATA_URLS = {
    "ml-100k": "http://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "ml-1m": "http://files.grouplens.org/datasets/movielens/ml-1m.zip",
}


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    r = requests.get(url, stream=True)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(1024 * 64):
            if chunk:
                f.write(chunk)


def unzip(path, out_dir):
    with zipfile.ZipFile(path, "r") as z:
        z.extractall(out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATA_URLS.keys()), default="ml-100k")
    parser.add_argument("--out_dir", default="data/raw")
    args = parser.parse_args()
    url = DATA_URLS[args.dataset]
    zip_path = os.path.join(args.out_dir, f"{args.dataset}.zip")
    os.makedirs(args.out_dir, exist_ok=True)
    download(url, zip_path)
    print("Extracting...")
    unzip(zip_path, args.out_dir)
    print("Done. Files saved to", args.out_dir)


if __name__ == "__main__":
    main()
