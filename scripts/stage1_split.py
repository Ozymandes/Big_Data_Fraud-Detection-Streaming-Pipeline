import argparse
from pathlib import Path
import pandas as pd

INPUT = Path("data/creditcard.csv")
OUTPUT_DIR = Path("data/chunks")


def split_dataframe(df: pd.DataFrame, n_chunks: int):
    """Slice df into n_chunks roughly equal-sized DataFrames, preserving order."""
    chunk_size = len(df) // n_chunks
    chunks = []
    for i in range(n_chunks):
        start = i * chunk_size
        end = len(df) if i == n_chunks - 1 else (i + 1) * chunk_size
        chunks.append(df.iloc[start:end].copy())
    return chunks


def inject_duplicates(chunks, n_dups: int, seed: int = 42):
   
    if len(chunks) < 8 or n_dups <= 0:
        return chunks
    source_idx, target_idx = 2, 7
    dup_rows = chunks[source_idx].sample(n=n_dups, random_state=seed)
    chunks[target_idx] = pd.concat([dup_rows, chunks[target_idx]], ignore_index=True)
    print(f"Injected {n_dups} duplicates from chunk_{source_idx:03d} into chunk_{target_idx:03d}")
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--no-inject", action="store_true")
    parser.add_argument("--dups", type=int, default=50)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading {INPUT} ...")
    df = pd.read_csv(INPUT).sort_values("Time").reset_index(drop=True)
    print(f"Loaded {len(df):,} rows. Fraud: {int(df['Class'].sum())} "
          f"({100*df['Class'].mean():.3f}%)")

    chunks = split_dataframe(df, args.chunks)
    if not args.no_inject:
        chunks = inject_duplicates(chunks, args.dups)

    for i, chunk in enumerate(chunks):
        path = OUTPUT_DIR / f"chunk_{i:03d}.csv"
        chunk.to_csv(path, index=False)
        print(f"  {path.name}  rows={len(chunk):>6}  "
              f"frauds={int(chunk['Class'].sum()):>3}")

    print(f"\nWrote {len(chunks)} chunks to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
