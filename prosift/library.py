"""Batch I/O and projection for prospective ligand libraries."""

from itertools import islice

import torch
import torch.nn.functional as F

from .ligand_encoder import encode_chemberta_batch, smiles_batch_to_morgan
from .runtime import autocast

LIBRARY_COLUMNS = ("Ligand_ID", "SMILES")


def read_smi(path):
    """Yield (ID, SMILES) rows from a whitespace-delimited SMILES file."""
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0].lower() == "smiles" and fields[1:] and fields[1].lower() in {
                "ligand_id", "id", "name", "zinc_id",
            }:
                continue
            yield (fields[1] if len(fields) > 1 else f"MOL_{line_number}", fields[0])


def batches(rows, batch_size):
    rows = iter(rows)
    while batch := list(islice(rows, batch_size)):
        yield batch


@torch.inference_mode()
def project_ligand_batch(rows, tokenizer, chemberta, model, device):
    smiles = [smiles for _, smiles in rows]
    fingerprints = torch.from_numpy(smiles_batch_to_morgan(smiles)).to(device)
    with autocast(device):
        bert = encode_chemberta_batch(smiles, tokenizer, chemberta, device)
        embeddings = model.encode_ligand_multimodal(bert, fingerprints)
    return F.normalize(embeddings.float(), dim=-1)
