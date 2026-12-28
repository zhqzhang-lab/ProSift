"""ChemBERTa token embeddings and Morgan fingerprints."""

from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

FP_BITS = 1024


@lru_cache(maxsize=16)
def morgan_generator(radius, n_bits):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def smiles_to_morgan_fp(smiles, radius=2, n_bits=FP_BITS):
    """Return a float32 bit vector. Invalid SMILES receive a zero vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    return morgan_generator(radius, n_bits).GetFingerprintAsNumPy(mol).astype(np.float32)


def smiles_batch_to_morgan(smiles_list):
    return np.stack([smiles_to_morgan_fp(smiles) for smiles in smiles_list])


def fingerprint_matrix(bitstrings, n_bits=FP_BITS):
    """Decode packed text columns. Right-pad short strings as in benchmark inputs."""
    normalized = []
    for value in bitstrings:
        value = str(value).strip()[:n_bits]
        if set(value) - {"0", "1"}:
            raise ValueError("Fingerprint columns must contain binary digits")
        normalized.append(value.ljust(n_bits, "0"))
    return (np.frombuffer("".join(normalized).encode("ascii"), dtype=np.uint8) - 48).reshape(-1, n_bits)


def encode_chemberta_batch(smiles_list, tokenizer, bert_model, device, max_length=128):
    inputs = tokenizer(
        list(smiles_list), return_tensors="pt", padding=True, truncation=True, max_length=max_length
    ).to(device)
    return bert_model(**inputs).last_hidden_state[:, 0, :]


@torch.inference_mode()
def encode_ligands_chemberta_and_fp(
    smiles_list, tokenizer, bert_model, device, batch_size=512, max_length=128
):
    """Return aligned CPU tensors with ChemBERTa features and Morgan bits."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not len(smiles_list):
        return torch.empty((0, bert_model.config.hidden_size)), torch.empty((0, FP_BITS))
    features = [
        encode_chemberta_batch(
            smiles_list[start:start + batch_size], tokenizer, bert_model, device, max_length
        ).float().cpu()
        for start in range(0, len(smiles_list), batch_size)
    ]
    fingerprints = smiles_batch_to_morgan(smiles_list)
    return torch.cat(features), torch.from_numpy(fingerprints)
