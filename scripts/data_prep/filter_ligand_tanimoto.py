"""Remove training ligands at or above a benchmark-active Tanimoto threshold."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.ligand_encoder import fingerprint_matrix, smiles_batch_to_morgan
from prosift.metrics import binary_activity
from prosift.runtime import positive_int, resolve_device


def read_table(path):
    return pd.read_csv(path, dtype={"fingerprint": str, "inhibitor": str, "SMILES": str}, keep_default_na=False)


def fingerprints(table, smiles_column):
    if "fingerprint" not in table:
        return smiles_batch_to_morgan(table[smiles_column])
    return fingerprint_matrix(table["fingerprint"])


@torch.inference_mode()
def filter_dataset(args):
    device = resolve_device(args.device)
    active_arrays = []
    for path in sorted(args.benchmark_dir.rglob("candidates.csv")):
        table = read_table(path)
        actives = table.loc[binary_activity(table["Is_Active"]).eq(1)]
        if not actives.empty:
            active_arrays.append(fingerprints(actives, "SMILES"))
    if not active_arrays:
        raise ValueError("No benchmark active ligands found")
    benchmark = torch.from_numpy(np.concatenate(active_arrays)).to(device=device, dtype=torch.float32)
    benchmark_counts = benchmark.sum(dim=1)
    del active_arrays

    original = kept = 0
    folders = sorted(folder for folder in args.train_dir.iterdir() if folder.is_dir())
    for folder in tqdm(folders, desc="Filtering ligands"):
        output = args.out_dir / folder.name
        output.mkdir(parents=True, exist_ok=True)
        sequence = folder / "protein.txt"
        if sequence.is_file():
            shutil.copyfile(sequence, output / sequence.name)
        for name in ("positives.csv", "negatives.csv"):
            source = folder / name
            if not source.is_file():
                continue
            table = read_table(source)
            mask = np.ones(len(table), dtype=bool)
            for start in range(0, len(table), args.batch_size):
                batch = table.iloc[start:start + args.batch_size]
                query = torch.from_numpy(fingerprints(batch, "inhibitor")).to(device=device, dtype=torch.float32)
                intersection = query @ benchmark.T
                union = query.sum(dim=1, keepdim=True) + benchmark_counts - intersection
                similarities = (intersection / union).nan_to_num(nan=0.0)
                mask[start:start + len(batch)] = (similarities.max(dim=1).values < args.threshold).cpu().numpy()
            table.loc[mask].to_csv(output / name, index=False)
            original += len(table)
            kept += int(mask.sum())
    print(f"Kept {kept:,} of {original:,} ligand rows across {len(folders):,} folders")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--batch-size", type=positive_int, default=5000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must lie in [0, 1]")
    if args.out_dir.resolve().is_relative_to(args.train_dir.resolve()):
        parser.error("--out-dir must be outside --train-dir")
    filter_dataset(args)


if __name__ == "__main__":
    main()
