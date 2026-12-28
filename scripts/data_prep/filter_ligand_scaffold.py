"""Remove training ligands sharing a generic Murcko scaffold with benchmark actives."""

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.metrics import binary_activity

BENCHMARK_SCAFFOLDS = set()


def get_generic_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold.GetNumAtoms():
            return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold))
    except (ValueError, RuntimeError):
        return ""
    return ""


def initialize_worker(scaffolds):
    global BENCHMARK_SCAFFOLDS
    BENCHMARK_SCAFFOLDS = scaffolds
    RDLogger.DisableLog("rdApp.*")


def filter_folder(folder, out_dir):
    output = out_dir / folder.name
    output.mkdir(parents=True, exist_ok=True)
    sequence = folder / "protein.txt"
    if sequence.is_file():
        shutil.copyfile(sequence, output / sequence.name)
    original = kept = 0
    for name in ("positives.csv", "negatives.csv"):
        source = folder / name
        if not source.is_file():
            continue
        data = pd.read_csv(source, dtype={"inhibitor": str, "fingerprint": str}, keep_default_na=False)
        keep = ~data["inhibitor"].map(get_generic_scaffold).isin(BENCHMARK_SCAFFOLDS)
        data.loc[keep].to_csv(output / name, index=False)
        original += len(data)
        kept += int(keep.sum())
    return original, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.out_dir.resolve().is_relative_to(args.train_dir.resolve()):
        parser.error("--out-dir must be outside --train-dir")

    RDLogger.DisableLog("rdApp.*")
    scaffolds = set()
    for path in sorted(args.benchmark_dir.rglob("candidates.csv")):
        table = pd.read_csv(path, usecols=["SMILES", "Is_Active"], dtype={"SMILES": str}, keep_default_na=False)
        actives = table.loc[binary_activity(table["Is_Active"]).eq(1), "SMILES"]
        scaffolds.update(actives.map(get_generic_scaffold))
    scaffolds.discard("")
    if not scaffolds:
        print("No ring-containing scaffolds found among benchmark actives")
        return

    folders = sorted(folder for folder in args.train_dir.iterdir() if folder.is_dir())
    original = kept = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker, initargs=(scaffolds,)
    ) as workers:
        counts = workers.map(partial(filter_folder, out_dir=args.out_dir), folders)
        for n_original, n_kept in tqdm(counts, total=len(folders), desc="Filtering scaffolds"):
            original += n_original
            kept += n_kept
    print(f"Kept {kept:,} of {original:,} ligand rows across {len(folders):,} folders")


if __name__ == "__main__":
    main()
