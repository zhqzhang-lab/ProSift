"""Mine ZINC hard negatives and pad each positive's anchored negative pool."""

import argparse
import csv
import multiprocessing
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.ligand_encoder import FP_BITS, morgan_generator
from prosift.runtime import positive_int

ZINC_HARD_MIN = 0.4
ZINC_HARD_MAX = 0.8
ZINC_HARD_LIMIT = 50
CROSS_TARGET_MAX = 0.6
CROSS_TARGET_LIMIT = 50
ZINC_PADDING_MAX = 0.4
NEGATIVES_PER_ANCHOR = 100

ZINC_POOL_LIMIT = 3_000_000
ZINC_SAMPLE_PER_CHUNK = 50_000
PADDING_BATCH_SIZE = 8192
PADDING_ROUNDS = 80
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pack_fingerprint(mol):
    return np.packbits(morgan_generator(2, FP_BITS).GetFingerprintAsNumPy(mol))


def append_negatives(out_dir, protein_id, rows, fingerprints):
    with (out_dir / f"protein_{protein_id}" / "negatives.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(
            (anchor, smiles, (np.unpackbits(fingerprints[smiles]) + 48).tobytes().decode("ascii"))
            for anchor, smiles in rows
        )


def prepare_positives(input_csv, out_dir, index):
    data = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    protein_ids, smiles_rows, matrix = [], [], []
    true_positives, fingerprints = [], {}
    for sequence, group in tqdm(data.groupby("sequence", sort=False), desc="Preparing positives"):
        if not sequence:
            continue
        # Folder indices are also the indices of the per-protein anchor sets.
        protein_id = len(true_positives)
        folder = out_dir / f"protein_{protein_id}"
        folder.mkdir()
        (folder / "protein.txt").write_text(sequence + "\n", encoding="utf-8")
        anchors = {}
        true_positives.append(anchors)
        with (folder / "positives.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["inhibitor", "fingerprint"])
            for smiles in group["inhibitor"].unique():
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or not smiles:
                    continue
                packed = pack_fingerprint(mol)
                fingerprints[smiles] = packed
                anchors[smiles] = None
                protein_ids.append(protein_id)
                smiles_rows.append(smiles)
                matrix.append(packed)
                writer.writerow([smiles, (np.unpackbits(packed) + 48).tobytes().decode("ascii")])
        with (folder / "negatives.csv").open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["source_pos", "inhibitor", "fingerprint"])

    if not matrix:
        raise ValueError("No valid positive molecules found")
    matrix = np.stack(matrix)
    index.add(matrix)
    positive_counts = np.unpackbits(matrix, axis=1).sum(axis=1)
    return protein_ids, smiles_rows, positive_counts, true_positives, fingerprints


def scan_zinc_paths(paths):
    RDLogger.DisableLog("rdApp.*")
    headers = {"smiles", "zinc_id", "id"}
    rows = []
    for path in paths:
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                fields = line.split()
                if not fields or fields[0].lower() in headers or len(fields[0]) < 5:
                    continue
                smiles = fields[0]
                mol = Chem.MolFromSmiles(smiles)
                if mol is None and len(fields) > 1 and fields[1].lower() not in headers:
                    smiles = fields[1]
                    mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    rows.append((smiles, pack_fingerprint(mol)))
    return rows


def mine_hard_batch(batch, args, index, positives, used, hard_counts):
    protein_ids, smiles_rows, popcounts, true_positives, _ = positives
    packed = np.stack([fingerprint for _, fingerprint in batch])
    query_counts = np.unpackbits(packed, axis=1).sum(axis=1, dtype=np.int64)[:, None]
    distances, indices = index.search(packed, args.top_k_search)
    valid = indices != -1
    positive_counts = popcounts[np.where(valid, indices, 0)].astype(np.int64)
    shared = query_counts + positive_counts - distances
    combined = query_counts + positive_counts + distances
    similarities = shared / (combined + 1e-9)
    eligible = valid & (similarities >= ZINC_HARD_MIN) & (similarities <= ZINC_HARD_MAX)
    batch_rows = defaultdict(list)
    batch_fingerprints = {}
    for q_idx, k_idx in zip(*np.where(eligible)):
        positive = indices[q_idx, k_idx]
        pid, anchor = protein_ids[positive], smiles_rows[positive]
        smiles, fingerprint = batch[q_idx]
        if hard_counts[(pid, anchor)] >= ZINC_HARD_LIMIT:
            continue
        if smiles in used[pid] or smiles in true_positives[pid]:
            continue
        hard_counts[(pid, anchor)] += 1
        used[pid].add(smiles)
        batch_rows[pid].append((anchor, smiles))
        batch_fingerprints[smiles] = fingerprint
    for pid, rows in batch_rows.items():
        append_negatives(args.out_dir, pid, rows, batch_fingerprints)


def mine_zinc(args, index, positives):
    paths = sorted(args.zinc_root.rglob("*.smi"))
    if not paths:
        raise ValueError("No ZINC .smi files found")
    chunks = [paths[start:start + args.file_chunk_size] for start in range(0, len(paths), args.file_chunk_size)]
    hard_counts = defaultdict(int)
    used = defaultdict(set)
    pool = []
    pending = []
    rng = random.Random(args.seed)
    with (
        ProcessPoolExecutor(
            max_workers=min(args.workers, len(chunks)), mp_context=multiprocessing.get_context("spawn")
        ) as executor,
        tqdm(total=len(paths), desc="Searching ZINC") as progress,
    ):
        futures = {executor.submit(scan_zinc_paths, chunk): len(chunk) for chunk in chunks}
        for future in as_completed(futures):
            rows = future.result()
            pending.extend(rows)
            progress.update(futures[future])
            if len(pool) < ZINC_POOL_LIMIT:
                pool.extend(rng.sample(rows, min(len(rows), ZINC_SAMPLE_PER_CHUNK)))
            consumed = len(pending) // args.search_batch_size * args.search_batch_size
            for start in range(0, consumed, args.search_batch_size):
                batch = pending[start:start + args.search_batch_size]
                mine_hard_batch(batch, args, index, positives, used, hard_counts)
            del pending[:consumed]
    if pending:
        mine_hard_batch(pending, args, index, positives, used, hard_counts)
    print(f"Mined {sum(hard_counts.values()):,} ZINC hard negatives")
    return pool, used, hard_counts


def sample_candidates(anchor_fp, pool, target_positives, used, needed, max_similarity, rng):
    names, fingerprints = pool
    if needed <= 0 or not len(names):
        return []
    selected = []
    for _ in range(PADDING_ROUNDS):
        indices = rng.integers(0, len(names), size=min(PADDING_BATCH_SIZE, len(names)))
        candidates = fingerprints[indices]
        shared = POPCOUNT[np.bitwise_and(candidates, anchor_fp)].sum(axis=1)
        combined = POPCOUNT[np.bitwise_or(candidates, anchor_fp)].sum(axis=1)
        for pos in np.flatnonzero(shared / np.maximum(combined, 1) < max_similarity):
            index = indices[pos]
            smiles = names[index]
            if smiles in target_positives or smiles in used:
                continue
            used.add(smiles)
            selected.append((smiles, fingerprints[index]))
            if len(selected) == needed:
                return selected
    return selected


def pad_negatives(args, positives, zinc_rows, used, hard_counts):
    _, _, _, true_positives, fingerprints = positives
    cross_pool = (list(fingerprints), np.stack(list(fingerprints.values())))
    zinc_pool = (
        [smiles for smiles, _ in zinc_rows],
        np.asarray([packed for _, packed in zinc_rows], dtype=np.uint8).reshape(-1, FP_BITS // 8),
    )

    def pad_protein(pid):
        anchors = true_positives[pid]
        used_smiles = set(used.get(pid, ()))
        rng = np.random.default_rng(args.seed + pid)
        cross_found = {}
        for anchor in anchors:
            cross_found[anchor] = sample_candidates(
                fingerprints[anchor], cross_pool, anchors, used_smiles,
                CROSS_TARGET_LIMIT, CROSS_TARGET_MAX, rng,
            )

        rows = []
        selected_fps = {}
        cross_count = zinc_count = 0
        for anchor in anchors:
            cross = cross_found[anchor]
            zinc = sample_candidates(
                fingerprints[anchor], zinc_pool, anchors, used_smiles,
                NEGATIVES_PER_ANCHOR - hard_counts.get((pid, anchor), 0) - len(cross),
                ZINC_PADDING_MAX, rng,
            )
            cross_count += len(cross)
            zinc_count += len(zinc)
            for smiles, packed in cross + zinc:
                rows.append((anchor, smiles))
                selected_fps[smiles] = packed

        if rows:
            append_negatives(args.out_dir, pid, rows, selected_fps)
        return cross_count, zinc_count

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        counts = executor.map(pad_protein, range(len(true_positives)))
        total_cross = total_zinc = 0
        for cross, zinc in tqdm(counts, total=len(true_positives), desc="Padding anchored pools"):
            total_cross += cross
            total_zinc += zinc
    print(f"Added {total_cross:,} cross-target negatives and {total_zinc:,} ZINC padding negatives")


def build(args):
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("Install FAISS before mining anchored negatives. See the README.") from exc

    gpu_available = hasattr(faiss, "GpuIndexBinaryFlat") and faiss.get_num_gpus() > 0
    faiss.omp_set_num_threads(args.search_threads)
    if args.index_device == "cuda" and not gpu_available:
        raise RuntimeError("FAISS GPU binary indexing is unavailable")
    if args.index_device != "cpu" and gpu_available:
        resources = faiss.StandardGpuResources()
        index = faiss.GpuIndexBinaryFlat(resources, FP_BITS)
    else:
        index = faiss.IndexBinaryFlat(FP_BITS)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Choose an empty dataset output directory")
    if not args.zinc_root.is_dir() or not args.input_csv.is_file():
        raise ValueError("Provide an existing input CSV and ZINC directory")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    positives = prepare_positives(args.input_csv, args.out_dir, index)
    zinc_rows, used, hard_counts = mine_zinc(args, index, positives)
    pad_negatives(args, positives, zinc_rows, used, hard_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--zinc-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--index-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=positive_int, default=28)
    parser.add_argument("--search-threads", type=positive_int, default=4)
    parser.add_argument("--file-chunk-size", type=positive_int, default=50)
    parser.add_argument("--search-batch-size", type=positive_int, default=50_000)
    parser.add_argument("--top-k-search", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=20260527)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        build(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
