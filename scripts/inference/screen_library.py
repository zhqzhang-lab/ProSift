"""Rank a prospective library against a single FASTA target."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.library import LIBRARY_COLUMNS, batches, project_ligand_batch, read_smi
from prosift.protein_encoder import encode_esm_sequence, read_fasta
from prosift.runtime import (
    CHEMBERTA_MODEL, ESM_MODEL, autocast, load_backbone, load_checkpoint, positive_int, resolve_device,
)


def select_top_k(chunks, top_k, protein):
    indices = np.empty(0, dtype=np.int64)
    scores = np.empty(0, dtype=np.float32)
    offset = 0
    for vectors in chunks:
        values = (vectors.float() @ protein.T).flatten().cpu().numpy()
        batch_indices = np.arange(offset, offset + len(values))
        offset += len(values)
        scores = np.concatenate((scores, values))
        indices = np.concatenate((indices, batch_indices))
        best = np.lexsort((indices, -scores))[:top_k]
        scores, indices = scores[best], indices[best]
    return indices, scores, offset


def lookup_metadata(rows, indices, expected_count):
    wanted = set(indices)
    selected = {}
    count = 0
    for index, row in enumerate(rows):
        count += 1
        if index in wanted:
            selected[index] = row
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} metadata rows, found {count}")
    return selected


def read_metadata(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not set(LIBRARY_COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected Ligand_ID and SMILES metadata columns")
        for row in reader:
            if not row["Ligand_ID"] or not row["SMILES"]:
                raise ValueError(f"{path}: missing ligand ID or SMILES on line {reader.line_num}")
            yield row["Ligand_ID"], row["SMILES"]


@torch.inference_mode()
def screen(args):
    records = read_fasta(args.fasta)
    if len(records) != 1:
        raise ValueError("Prospective screening requires exactly one FASTA record")
    target, sequence = next(iter(records.items()))
    device = resolve_device(args.device)
    model = load_checkpoint(args.checkpoint, device)

    esm_tokenizer, esm = load_backbone(args.esm_model, device)
    raw_protein = encode_esm_sequence(sequence, esm_tokenizer, esm, device, args.truncate_1024)
    protein = F.normalize(model.prot_projection(raw_protein), dim=-1)
    del esm, esm_tokenizer
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"Encoded {target} ({len(sequence)} residues) on {device}")

    if args.smi:
        tokenizer, chemberta = load_backbone(args.chemberta_model, device)
        chunks = (
            project_ligand_batch(rows, tokenizer, chemberta, model, device)
            for rows in batches(read_smi(args.smi), args.batch_size)
        )
    elif args.ligand_emb_npy:
        vectors = np.load(args.ligand_emb_npy, mmap_mode="r", allow_pickle=False)
        if vectors.dtype != np.float16 or vectors.ndim != 2 or vectors.shape[1] != model.projection_dim:
            raise ValueError(f"Expected a float16 array with shape (N, {model.projection_dim})")
        chunks = (
            torch.from_numpy(vectors[start:start + args.batch_size].copy()).to(device)
            for start in range(0, len(vectors), args.batch_size)
        )
    else:
        if args.seed is not None:
            torch.manual_seed(args.seed)

        def synthetic_chunks():
            for start in range(0, args.synthetic_n, args.batch_size):
                size = min(args.batch_size, args.synthetic_n - start)
                bert = torch.randn((size, model.bert_hidden_dim), device=device)
                bits = (torch.rand((size, 1024), device=device) > 0.85).float()
                with autocast(device):
                    projected = model.encode_ligand_multimodal(bert, bits)
                yield F.normalize(projected.float(), dim=-1)

        chunks = synthetic_chunks()

    start = time.perf_counter()
    indices, scores, count = select_top_k(chunks, args.top_k, protein)
    elapsed = time.perf_counter() - start
    if not count:
        raise ValueError("The ligand library is empty")

    if args.smi:
        metadata = lookup_metadata(read_smi(args.smi), indices, count)
    elif args.ligand_meta_tsv:
        metadata = lookup_metadata(read_metadata(args.ligand_meta_tsv), indices, count)
    else:
        metadata = {index: (f"SYN_{index + 1}", "") for index in indices}

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Rank", "Target_ID", *LIBRARY_COLUMNS, "Score"])
            for rank, (index, score) in enumerate(zip(indices, scores), start=1):
                writer.writerow([rank, target, *metadata[index], f"{score:.8f}"])
        print(f"Saved {len(indices):,} ranked rows to {args.out_csv}")
    print(f"Scored {count:,} ligands in {elapsed:.3f} s ({count / elapsed:,.0f} ligands/s)")
    print(f"Top hit {metadata[indices[0]][0]} scored {scores[0]:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smi", type=Path, help="Cold start from SMILES [ID] rows")
    mode.add_argument("--ligand-emb-npy", type=Path, help="Warm start from a float16 embedding matrix")
    mode.add_argument("--synthetic-n", type=positive_int, help="Benchmark with N synthetic ligand features")
    parser.add_argument("--ligand-meta-tsv", type=Path, help="Row-aligned metadata for warm start")
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--esm-model", default=ESM_MODEL)
    parser.add_argument("--chemberta-model", default=CHEMBERTA_MODEL)
    parser.add_argument("--top-k", type=positive_int, default=2000)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--out-csv", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--truncate-1024", action="store_true", help="Use legacy truncation to 1024 tokens")
    parser.add_argument("--seed", type=int, help="Random seed for synthetic mode")
    args = parser.parse_args()
    if bool(args.ligand_emb_npy) != bool(args.ligand_meta_tsv):
        parser.error("--ligand-emb-npy and --ligand-meta-tsv must be supplied together")
    try:
        screen(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
