"""Training pairs and one-to-one anchored negative pools."""

import csv
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

LOGGER = logging.getLogger(__name__)


def protein_folders(root_dir):
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory {root}")
    return sorted(folder for folder in root.glob("protein_*") if folder.is_dir())


class BioCLIPDataset(Dataset):
    """Sample negatives from each positive's pool, with fixed validation draws."""

    def __init__(self, root_dir, lig_to_idx, num_negatives=100, is_val=False):
        if num_negatives < 1:
            raise ValueError("num_negatives must be positive")
        self.num_negatives = num_negatives
        self.is_val = is_val
        self.all_pairs = []

        for folder in protein_folders(root_dir):
            positive_path, negative_path = folder / "positives.csv", folder / "negatives.csv"
            protein_path = folder / "protein.txt"
            if not all(path.is_file() for path in (positive_path, negative_path, protein_path)):
                continue
            pools = defaultdict(list)
            with negative_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    anchor, smiles = row.get("source_pos"), row.get("inhibitor")
                    if anchor and smiles in lig_to_idx:
                        pools[anchor].append(lig_to_idx[smiles])

            sequence = protein_path.read_text(encoding="utf-8").strip()
            if not pools or not sequence:
                continue
            pools = {anchor: np.array(pool, dtype=np.int32) for anchor, pool in pools.items()}
            with positive_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    smiles = row.get("inhibitor")
                    if smiles not in lig_to_idx or smiles not in pools:
                        continue
                    pool = pools[smiles]
                    if is_val:
                        rng = np.random.RandomState(42 + len(self.all_pairs))
                        pool = rng.choice(pool, num_negatives, replace=len(pool) < num_negatives)
                    self.all_pairs.append((sequence, lig_to_idx[smiles], pool))

        LOGGER.info("Loaded %s anchored pairs from %s", len(self.all_pairs), root_dir)

    def __len__(self):
        return len(self.all_pairs)

    def __getitem__(self, index):
        sequence, pos_idx, pool = self.all_pairs[index]
        if not self.is_val:
            if len(pool) >= self.num_negatives:
                indices = torch.randperm(len(pool))[:self.num_negatives]
            else:
                indices = torch.randint(len(pool), (self.num_negatives,))
            pool = pool[indices.numpy()]
        return {
            "protein_seq": sequence,
            "pos_idx": pos_idx,
            "neg_indices": torch.tensor(pool, dtype=torch.long),
        }
