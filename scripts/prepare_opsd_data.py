"""Duplicate the full-image column for the full-image self-teacher baseline."""
import argparse
from pathlib import Path
import pandas as pd

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='./data')
    args = parser.parse_args()
    root = Path(args.data_dir)
    frame = pd.read_parquet(root / 'train.parquet')
    frame['full_images'] = frame['images'].copy()
    frame.to_parquet(root / 'train_opsd.parquet', index=False)
    print(root / 'train_opsd.parquet')
