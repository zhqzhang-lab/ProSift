"""Train ProSift with hard-negative InfoNCE and target-specific negative pools."""

import argparse
import csv
import hashlib
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prosift.dataset import BioCLIPDataset, protein_folders
from prosift.ligand_encoder import FP_BITS, encode_chemberta_batch, smiles_to_morgan_fp
from prosift.model import MultiModalBioCLIP
from prosift.protein_encoder import DIRECT_PROTEIN_RESIDUES
from prosift.runtime import ESM_MODEL, CHEMBERTA_MODEL, autocast, load_backbone, positive_int, resolve_device

LOGGER = logging.getLogger(__name__)
PROTEIN_DIM = 1280
LIGAND_DIM = 768


def cache_path(cache_dir, prefix, inputs, model_name):
    model_path = Path(model_name)
    digest = hashlib.sha256()
    if model_path.is_dir():
        digest.update(str(model_path.resolve()).encode())
        inputs = [*inputs, *(path for path in sorted(model_path.iterdir()) if path.is_file())]
    else:
        digest.update(model_name.encode())
    for path in inputs:
        if path.is_file():
            stat = path.stat()
            digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return cache_dir / f"{prefix}_{digest.hexdigest()[:20]}.pt"


def save_torch(data, path):
    with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(data, handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def scan_ligands(folder):
    ligands = {}
    for name in ("positives.csv", "negatives.csv"):
        path = folder / name
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                smiles = row.get("inhibitor", "")
                fingerprint = row.get("fingerprint", "") or ""
                if smiles and (smiles not in ligands or fingerprint):
                    ligands[smiles] = fingerprint
    return ligands


@torch.no_grad()
def protein_features(folders, args, device):
    paths = [folder / "protein.txt" for folder in folders]
    path = cache_path(args.cache_dir, "proteins", paths, args.esm_model)
    if path.exists():
        LOGGER.info("Loading protein feature cache %s", path)
        cache = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        return cache["seq_to_idx"], cache["embs"]

    sequences = sorted({
        sequence for file in paths if file.is_file()
        if (sequence := file.read_text(encoding="utf-8").strip())
    })
    if not sequences:
        raise ValueError("No protein sequences found")
    tokenizer, model = load_backbone(args.esm_model, device)
    embeddings = torch.empty((len(sequences), PROTEIN_DIM), dtype=torch.float32)
    for start in tqdm(range(0, len(sequences), args.protein_batch_size), desc="Encoding proteins"):
        batch = sequences[start:start + args.protein_batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True,
            max_length=DIRECT_PROTEIN_RESIDUES + 2,
        ).to(device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        embeddings[start:start + len(batch)] = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu()

    lookup = {sequence: index for index, sequence in enumerate(sequences)}
    save_torch({"seq_to_idx": lookup, "embs": embeddings}, path)
    return lookup, embeddings


@torch.no_grad()
def ligand_features(folders, args, device):
    inputs = [folder / name for folder in folders for name in ("positives.csv", "negatives.csv")]
    path = cache_path(args.cache_dir, "ligands", inputs, args.chemberta_model)
    if path.exists():
        LOGGER.info("Loading ligand feature cache %s", path)
        cache = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        return cache["smi_to_idx"], cache["embs"], cache["fps"]

    ligand_bits = {}
    with ProcessPoolExecutor(max_workers=min(args.scan_workers, len(folders))) as executor:
        for found in tqdm(executor.map(scan_ligands, folders), total=len(folders), desc="Scanning ligand CSVs"):
            for smiles, fingerprint in found.items():
                if smiles not in ligand_bits or fingerprint:
                    ligand_bits[smiles] = fingerprint
    if not ligand_bits:
        raise ValueError("No training ligands found")

    smiles_list = list(ligand_bits)
    fingerprints = torch.empty((len(smiles_list), FP_BITS), dtype=torch.uint8)
    for index, (smiles, bits) in enumerate(tqdm(ligand_bits.items(), desc="Preparing fingerprints")):
        if len(bits) == FP_BITS and not (set(bits) - {"0", "1"}):
            packed = np.frombuffer(bits.encode("ascii"), dtype=np.uint8) - 48
        else:
            packed = smiles_to_morgan_fp(smiles).astype(np.uint8)
        fingerprints[index] = torch.from_numpy(packed)

    tokenizer, model = load_backbone(args.chemberta_model, device)
    embeddings = torch.empty((len(smiles_list), LIGAND_DIM), dtype=torch.float32)
    for start in tqdm(range(0, len(smiles_list), args.ligand_batch_size), desc="Encoding ligands"):
        batch = smiles_list[start:start + args.ligand_batch_size]
        embeddings[start:start + len(batch)] = encode_chemberta_batch(batch, tokenizer, model, device).cpu()

    lookup = {smiles: index for index, smiles in enumerate(smiles_list)}
    save_torch({"smi_to_idx": lookup, "embs": embeddings, "fps": fingerprints}, path)
    return lookup, embeddings, fingerprints


def batch_logits(model, batch, protein_cache, ligand_cache, device):
    protein_lookup, proteins = protein_cache
    _, ligands, fingerprints = ligand_cache
    protein_indices = [protein_lookup[sequence] for sequence in batch["protein_seq"]]
    protein = proteins[protein_indices].to(device)
    positives, negatives = batch["pos_idx"], batch["neg_indices"]
    pos_text, neg_text = ligands[positives].to(device), ligands[negatives].to(device)
    pos_bits = fingerprints[positives].to(device=device, dtype=torch.float32)
    neg_bits = fingerprints[negatives].to(device=device, dtype=torch.float32)

    if model.training:
        pos_text = F.dropout(pos_text, p=0.15)
        neg_text = F.dropout(neg_text, p=0.15)
        pos_bits = pos_bits * (torch.rand_like(pos_bits) > 0.15)
        neg_bits = neg_bits * (torch.rand_like(neg_bits) > 0.15)

    protein, positive, negatives, scale = model(protein, pos_text, pos_bits, neg_text, neg_bits)
    positive_score = (protein * positive).sum(dim=-1, keepdim=True)
    negative_scores = torch.bmm(negatives, protein.unsqueeze(-1)).squeeze(-1)
    return torch.cat((positive_score, negative_scores), dim=1) * scale


def hard_negative_loss(logits):
    truth = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, truth)


@torch.no_grad()
def validate(model, loader, protein_cache, ligand_cache, device):
    model.eval()
    loss_total = reciprocal_rank_total = 0.0
    correct = count = 0
    for batch in loader:
        logits = batch_logits(model, batch, protein_cache, ligand_cache, device)
        size = logits.shape[0]
        loss_total += hard_negative_loss(logits).item() * size
        ranks = (logits.argsort(dim=1, descending=True) == 0).nonzero(as_tuple=True)[1] + 1
        reciprocal_rank_total += ranks.float().reciprocal().sum().item()
        correct += logits.argmax(dim=1).eq(0).sum().item()
        count += size
    return loss_total / count, reciprocal_rank_total / count, correct / count


def train(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    train_folders = protein_folders(args.train_dir)
    val_folders = protein_folders(args.val_dir)
    if not train_folders or not val_folders:
        raise ValueError("Both splits must contain protein_* folders")

    folders = train_folders + val_folders
    ligand_cache = ligand_features(folders, args, device)
    protein_cache = protein_features(folders, args, device)
    train_data = BioCLIPDataset(args.train_dir, ligand_cache[0], args.num_negatives)
    val_data = BioCLIPDataset(args.val_dir, ligand_cache[0], args.num_negatives, is_val=True)
    if not train_data or not val_data:
        raise ValueError("Both splits must contain usable positive pairs with anchored negatives")

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.loader_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.loader_workers > 0,
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    val_loader = DataLoader(val_data, **loader_options)

    model = MultiModalBioCLIP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8, cooldown=2, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_mrr = -float("inf")
    stalled = 0

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_total = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                logits = batch_logits(model, batch, protein_cache, ligand_cache, device)
                loss = hard_negative_loss(logits)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item()
        val_loss, mrr, accuracy = validate(model, val_loader, protein_cache, ligand_cache, device)
        scheduler.step(mrr)
        LOGGER.info(
            "Epoch %d | %.1f s | train loss %.4f | val loss %.4f | val MRR %.4f | val top-1 %.2f%%",
            epoch, time.perf_counter() - started, loss_total / len(train_loader), val_loss, mrr, accuracy * 100,
        )
        if mrr > best_mrr:
            best_mrr, stalled = mrr, 0
            save_torch(model.state_dict(), args.out_dir / "best.pth")
        else:
            stalled += 1
            if stalled >= args.patience:
                LOGGER.info("Early stopping after %d epochs without improved validation MRR", stalled)
                break

    save_torch(model.state_dict(), args.out_dir / "last.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--esm-model", default=ESM_MODEL)
    parser.add_argument("--chemberta-model", default=CHEMBERTA_MODEL)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-negatives", type=positive_int, default=100)
    parser.add_argument("--protein-batch-size", type=positive_int, default=16)
    parser.add_argument("--ligand-batch-size", type=positive_int, default=1024)
    parser.add_argument("--scan-workers", type=positive_int, default=4)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--patience", type=positive_int, default=5)
    args = parser.parse_args()
    if args.lr <= 0 or args.loader_workers < 0:
        parser.error("Use a positive learning rate and a nonnegative loader worker count")
    if args.train_dir.resolve() == args.val_dir.resolve():
        parser.error("Training and validation directories must be distinct")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.out_dir / "training.log", encoding="utf-8")],
    )
    try:
        train(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
