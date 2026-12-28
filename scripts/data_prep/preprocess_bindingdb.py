"""Filter the BindingDB TSV and extract canonical positive pairs."""

import argparse
import csv
from multiprocessing import Pool, cpu_count
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors


def process_line(line):
    if line.startswith("BindingDB"):
        return None

    fields = line.rstrip("\n").split("\t")
    if len(fields) < 45:
        return None

    row_id, smiles, ic50, kd, sequence, target = (fields[i] for i in (0, 1, 9, 10, 40, 44))
    if not smiles or smiles.strip().lower() == "null" or len(sequence) > 1024:
        return None

    affinity = ic50 or kd
    if ">" in affinity or "<" in affinity:
        affinity = affinity[1:]
    try:
        if float(affinity) >= 5000:
            return None
    except ValueError:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Descriptors.MolWt(mol) > 500:
        return None
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return row_id, canonical, target, sequence


def quiet_rdkit():
    RDLogger.DisableLog("rdApp.*")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cpu_count())
    parser.add_argument("--chunk-size", type=int, default=200)
    args = parser.parse_args()
    if min(args.workers, args.chunk_size) < 1:
        parser.error("--workers and --chunk-size must be positive")
    if args.input_tsv.resolve() == args.out_csv.resolve():
        parser.error("Input and output paths must be distinct")

    seen = set()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input_tsv.open(encoding="utf-8") as source,
        args.out_csv.open("w", newline="", encoding="utf-8") as output,
        Pool(processes=args.workers, initializer=quiet_rdkit) as pool,
    ):
        writer = csv.writer(output)
        writer.writerow(["BindingDB_id", "inhibitor", "uniprot_id", "sequence"])
        for row in pool.imap_unordered(process_line, source, chunksize=args.chunk_size):
            if row is None:
                continue
            key = (row[1], row[2])
            if key not in seen:
                seen.add(key)
                writer.writerow(row)
    print(f"Wrote {len(seen):,} BindingDB pairs to {args.out_csv}")


if __name__ == "__main__":
    main()
