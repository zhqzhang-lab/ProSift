"""Screen labelled candidates for DUD-E, DUD-AD, DEKOIS 2.0, or LIT-PCBA."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.ligand_encoder import encode_chemberta_batch, fingerprint_matrix, smiles_batch_to_morgan
from prosift.metrics import binary_activity, evaluate_screening_dataframe
from prosift.protein_encoder import encode_esm_sequence, read_fasta
from prosift.runtime import (
    CHEMBERTA_MODEL, ESM_MODEL, autocast, load_backbone, load_checkpoint, positive_int, resolve_device,
)

REQUIRED_COLUMNS = {"Ligand_ID", "SMILES", "Is_Active"}
RESULT_COLUMNS = ["Target_ID", "Ligand_ID", "SMILES", "Score", "Is_Active"]
BENCHMARK_NAMES = {
    "dude": "DUD-E",
    "dudad": "DUD-AD",
    "dekois2": "DEKOIS 2.0",
    "dekois20": "DEKOIS 2.0",
    "litpcba": "LIT-PCBA",
}


def benchmark_name(value):
    key = "".join(char for char in value.lower() if char.isalnum())
    if key not in BENCHMARK_NAMES:
        raise argparse.ArgumentTypeError("choose DUD-E, DUD-AD, DEKOIS 2.0, or LIT-PCBA")
    return BENCHMARK_NAMES[key]


@torch.inference_mode()
def screen(args):
    proteins = read_fasta(args.fasta)
    inputs = [
        (target, sequence, args.candidates_dir / target / "candidates.csv")
        for target, sequence in proteins.items()
    ]
    available = [(target, seq, path) for target, seq, path in inputs if path.is_file()]
    if not available:
        raise ValueError("No <target>/candidates.csv files matched FASTA identifiers")
    if len(available) < len(inputs):
        print(f"Skipped {len(inputs) - len(available)} FASTA records without candidate files")

    device = resolve_device(args.device)
    model = load_checkpoint(args.checkpoint, device)
    esm_tokenizer, esm_model = load_backbone(args.esm_model, device)
    bert_tokenizer, bert_model = load_backbone(args.chemberta_model, device)
    results = []

    for target, sequence, path in tqdm(available, desc=f"Screening {args.benchmark_name}"):
        candidates = pd.read_csv(path, dtype={"fingerprint": str, "Ligand_ID": str, "SMILES": str}, keep_default_na=False)
        missing = REQUIRED_COLUMNS.difference(candidates)
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        if candidates.empty:
            continue
        candidates["Is_Active"] = binary_activity(candidates["Is_Active"])
        with autocast(device):
            raw = encode_esm_sequence(sequence, esm_tokenizer, esm_model, device, args.truncate_1024)
            protein = F.normalize(model.prot_projection(raw).float(), dim=-1)

        scores = np.empty(len(candidates), dtype=np.float32)
        for start in range(0, len(candidates), args.batch_size):
            batch = candidates.iloc[start:start + args.batch_size]
            smiles = batch["SMILES"].tolist()
            if "fingerprint" in batch:
                fingerprints = fingerprint_matrix(batch["fingerprint"])
            else:
                fingerprints = smiles_batch_to_morgan(smiles)
            bits = torch.from_numpy(fingerprints).to(device=device, dtype=torch.float32)
            with autocast(device):
                bert = encode_chemberta_batch(smiles, bert_tokenizer, bert_model, device)
                ligands = model.encode_ligand_multimodal(bert, bits)
                values = (protein @ ligands.T).squeeze(0)
            scores[start:start + len(batch)] = values.float().cpu().numpy()

        candidates["Target_ID"] = target
        candidates["Score"] = scores
        results.append(candidates[RESULT_COLUMNS])

    if not results:
        raise ValueError("All matching candidate files were empty")
    results = pd.concat(results, ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_csv, index=False)
    print(f"Saved {len(results):,} candidate scores to {args.out_csv}")
    evaluate_screening_dataframe(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-name", type=benchmark_name, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--esm-model", default=ESM_MODEL)
    parser.add_argument("--chemberta-model", default=CHEMBERTA_MODEL)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--truncate-1024", action="store_true", help="Use legacy truncation to 1024 tokens")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        screen(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
