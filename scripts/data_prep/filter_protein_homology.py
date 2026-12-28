"""Move protein folders with MMseqs2 hits against a benchmark FASTA."""

import argparse
import csv
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def write_query_fasta(train_dir, output):
    folders = {}
    with output.open("w", encoding="utf-8") as handle:
        for folder in sorted(train_dir.glob("protein_*")):
            source = folder / "protein.txt"
            if source.is_file():
                sequence = source.read_text(encoding="utf-8").strip()
                if sequence:
                    folders[folder.name] = folder
                    handle.write(f">{folder.name}\n{sequence}\n")
    return folders


def filter_homology(args):
    if not args.train_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {args.train_dir}")
    if not args.benchmark_fasta.is_file():
        raise ValueError(f"Benchmark FASTA does not exist: {args.benchmark_fasta}")
    if args.train_dir.resolve() == args.excluded_dir.resolve():
        raise ValueError("Training and exclusion directories must be distinct")
    with TemporaryDirectory(dir=args.temp_dir, prefix="prosift-mmseqs-") as directory:
        directory = Path(directory)
        query, matches = directory / "query.fasta", directory / "matches.tsv"
        folders = write_query_fasta(args.train_dir, query)
        if not folders:
            raise ValueError("No protein sequences found in the training directory")

        subprocess.run(
            [
                args.mmseqs, "easy-search", str(query), str(args.benchmark_fasta), str(matches),
                str(directory / "work"), "--min-seq-id", str(args.min_seq_id),
                "-e", str(args.e_value), "--threads", str(args.threads),
                "--format-output", "query,target,pident",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        hits = {}
        with matches.open(encoding="utf-8") as handle:
            for query_id, target, identity in csv.reader(handle, delimiter="\t"):
                if query_id in folders:
                    hits.setdefault(query_id, (target, identity))

    for query_id in hits:
        destination = args.excluded_dir / query_id
        if destination.exists():
            raise FileExistsError(f"Exclusion folder already exists: {destination}")
    if hits:
        args.excluded_dir.mkdir(parents=True, exist_ok=True)
    for query_id, (target, identity) in hits.items():
        shutil.move(folders[query_id], args.excluded_dir / query_id)
        print(f"Moved {query_id} (match {target}, {identity}% identity)")
    print(f"Moved {len(hits):,} of {len(folders):,} protein folders")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--benchmark-fasta", type=Path, required=True)
    parser.add_argument("--excluded-dir", type=Path, required=True)
    parser.add_argument("--temp-dir", type=Path, help="Parent directory for MMseqs2 scratch files")
    parser.add_argument("--mmseqs", default="mmseqs", help="MMseqs2 executable")
    parser.add_argument("--min-seq-id", type=float, default=0.0)
    parser.add_argument("--e-value", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    if not 0 <= args.min_seq_id <= 1 or args.e_value <= 0 or args.threads <= 0:
        parser.error("Use a sequence identity in [0, 1] and positive E-value and thread count")
    try:
        filter_homology(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
