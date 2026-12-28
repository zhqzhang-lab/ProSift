"""Precompute normalized ProSift ligand embeddings and row-aligned metadata."""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.library import LIBRARY_COLUMNS, batches, project_ligand_batch, read_smi
from prosift.runtime import CHEMBERTA_MODEL, load_backbone, load_checkpoint, positive_int, resolve_device


def precompute(args):
    if args.out_npy.resolve() == args.out_tsv.resolve():
        raise ValueError("Embedding and metadata outputs must use distinct paths")
    if args.smi.resolve() in {args.out_npy.resolve(), args.out_tsv.resolve()}:
        raise ValueError("Input and output paths must be distinct")

    count = sum(1 for _ in read_smi(args.smi))
    if not count:
        raise ValueError("The ligand library is empty")
    device = resolve_device(args.device)
    model = load_checkpoint(args.checkpoint, device)
    tokenizer, chemberta = load_backbone(args.chemberta_model, device)

    temp_paths = []
    try:
        for output_path in (args.out_npy, args.out_tsv):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(prefix=f".{output_path.name}.", dir=output_path.parent, delete=False) as handle:
                temp_paths.append(Path(handle.name))
        array_path, metadata_path = temp_paths
        vectors = np.lib.format.open_memmap(
            array_path, mode="w+", dtype=np.float16, shape=(count, model.projection_dim)
        )
        with metadata_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(LIBRARY_COLUMNS)
            offset = 0
            with tqdm(total=count, unit="ligand", desc="Encoding library") as progress:
                for rows in batches(read_smi(args.smi), args.batch_size):
                    projected = project_ligand_batch(rows, tokenizer, chemberta, model, device)
                    stop = offset + len(rows)
                    vectors[offset:stop] = projected.to(dtype=torch.float16).cpu().numpy()
                    writer.writerows(rows)
                    offset = stop
                    progress.update(len(rows))
            if offset != count:
                raise ValueError("The ligand library changed during precomputation")
        vectors.flush()
        del vectors
        array_path.replace(args.out_npy)
        metadata_path.replace(args.out_tsv)
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)

    print(f"Saved {count:,} embeddings to {args.out_npy} and metadata to {args.out_tsv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smi", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--chemberta-model", default=CHEMBERTA_MODEL)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--out-npy", type=Path, required=True)
    parser.add_argument("--out-tsv", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        precompute(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
