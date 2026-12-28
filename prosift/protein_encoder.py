"""ESM-2 encodings for individual protein sequences."""

from itertools import accumulate

import torch

DIRECT_PROTEIN_RESIDUES = 1022
LONG_PROTEIN_WINDOW_RESIDUES = 1024


def read_fasta(path):
    """Return sequences keyed by their FASTA identifiers (first header field)."""
    records = {}
    name = None
    chunks = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records[name] = "".join(chunks)
                fields = line[1:].split()
                if not fields or fields[0] in records:
                    raise ValueError(f"{path}: empty or duplicate FASTA identifier")
                name, chunks = fields[0], []
            elif name is None:
                raise ValueError(f"{path}: expected a FASTA header before the sequence")
            else:
                chunks.append("".join(line.split()).upper())
    if name is not None:
        records[name] = "".join(chunks)
    if not records or not all(records.values()):
        raise ValueError(f"{path}: expected nonempty FASTA records")
    return records


def window_ranges(seq_len, window_size):
    """Return half-open windows, with the final full window anchored to the tail."""
    if seq_len < 0 or window_size < 1:
        raise ValueError("Sequence length must be nonnegative and window size positive")
    if seq_len <= window_size:
        return [(0, seq_len)]
    final_start = seq_len - window_size
    starts = list(range(0, final_start + 1, window_size))
    if starts[-1] != final_start:
        starts.append(final_start)
    return [(start, start + window_size) for start in starts]


def encode_esm_sequence(seq, tokenizer, esm_model, device, truncate_1024=False):
    """Return one pooled ESM-2 feature row, using overlap weighting for long sequences."""
    if not seq:
        raise ValueError("Protein sequence is empty")
    if truncate_1024 or len(seq) <= DIRECT_PROTEIN_RESIDUES:
        options = {"max_length": DIRECT_PROTEIN_RESIDUES + 2} if truncate_1024 else {}
        inputs = tokenizer(
            [seq], return_tensors="pt", padding=True, truncation=truncate_1024, **options
        ).to(device)
        output = esm_model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        return (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    ranges = window_ranges(len(seq), LONG_PROTEIN_WINDOW_RESIDUES)
    coverage_delta = [0] * (len(seq) + 1)
    for start, stop in ranges:
        coverage_delta[start] += 1
        coverage_delta[stop] -= 1
    coverage = list(accumulate(coverage_delta[:-1]))

    pooled_sum = None
    for start, stop in ranges:
        inputs = tokenizer(
            [seq[start:stop]], return_tensors="pt", padding=True, truncation=False
        ).to(device)
        output = esm_model(**inputs).last_hidden_state
        residues = output[0, 1:-1].float()
        if len(residues) != stop - start:
            raise RuntimeError("ESM tokenizer did not produce one token per residue")
        counts = residues.new_tensor(coverage[start:stop]).unsqueeze(-1)
        window_sum = (residues / counts).sum(dim=0)
        pooled_sum = window_sum if pooled_sum is None else pooled_sum + window_sum
    return (pooled_sum / len(seq)).unsqueeze(0)
