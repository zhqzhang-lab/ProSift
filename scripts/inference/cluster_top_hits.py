"""Diversify a ranked ligand list with per-scaffold representative quotas."""

import argparse
import csv
from collections import defaultdict
from itertools import islice
from math import isfinite
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

DETAIL_COLUMNS = [
    "Original_Rank", "Scaffold", "Scaffold_Size", "Scaffold_Selected_Rank",
    "Scaffold_Quota", "Clustered_Final_Rank",
]
SUMMARY_COLUMNS = [
    "Scaffold", "Scaffold_Size", "Scaffold_Quota", "Selected_By_Quota",
    "Best_Score", "Best_Ligand_ID", "Best_Original_Rank",
]


def get_scaffold(smiles, ligand_id, scaffold_mode):
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return f"invalid:{ligand_id}"
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if not core.GetNumAtoms():
        return f"acyclic:{Chem.MolToSmiles(mol, canonical=True)}"
    if scaffold_mode == "generic":
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    return Chem.MolToSmiles(core, canonical=True)


def quota_for_size(size):
    if size <= 2:
        return 1
    if size <= 9:
        return 2
    return 3


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def cluster_top_hits(input_csv, output_dir, top_n, output_limit, scaffold_mode, old_cluster_csv):
    families = defaultdict(list)
    with input_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        score_column = "Score" if "Score" in columns else "Predicted_Score"
        required = {"Ligand_ID", "SMILES", score_column}
        if not required.issubset(columns):
            raise ValueError("Expected Ligand_ID, SMILES, and Score (or Predicted_Score)")
        targets = set()
        for rank, row in enumerate(islice(reader, top_n), start=1):
            targets.add(row.get("Target_ID"))
            score = float(row[score_column])
            if not isfinite(score):
                raise ValueError(f"Expected a finite score at rank {rank}")
            scaffold = get_scaffold(row["SMILES"], row["Ligand_ID"], scaffold_mode)
            families[scaffold].append((score, rank, row))
        if len(targets) > 1:
            raise ValueError("Provide a ranked list for a single target")

    summary = []
    selected = []
    ordered_families = sorted(families.items(), key=lambda item: max(row[0] for row in item[1]), reverse=True)
    for scaffold, members in ordered_families:
        members.sort(key=lambda item: (-item[0], item[1]))
        size = len(members)
        quota = quota_for_size(size)
        _, best_rank, best = members[0]
        summary.append({
            "Scaffold": scaffold,
            "Scaffold_Size": size,
            "Scaffold_Quota": quota,
            "Selected_By_Quota": min(size, quota),
            "Best_Score": best[score_column],
            "Best_Ligand_ID": best["Ligand_ID"],
            "Best_Original_Rank": best_rank,
        })
        for family_rank, (score, original_rank, row) in enumerate(members[:quota], start=1):
            row.update({
                "Original_Rank": original_rank,
                "Scaffold": scaffold,
                "Scaffold_Size": size,
                "Scaffold_Selected_Rank": family_rank,
                "Scaffold_Quota": quota,
            })
            selected.append((score, original_rank, row))

    selected.sort(key=lambda item: (-item[0], item[1]))
    hits = [row for _, _, row in selected[:output_limit]]
    for final_rank, row in enumerate(hits, start=1):
        row["Clustered_Final_Rank"] = final_rank

    hits_path = output_dir / "clustered_hits.csv"
    summary_path = output_dir / "scaffold_summary.csv"
    overlap_path = output_dir / "scaffold_overlap.csv"
    outputs = {hits_path.resolve(), summary_path.resolve()}
    if old_cluster_csv:
        outputs.add(overlap_path.resolve())
    inputs = {input_csv.resolve()}
    if old_cluster_csv:
        inputs.add(old_cluster_csv.resolve())
    if inputs & outputs:
        raise ValueError("Input and output paths must be distinct")

    write_csv(hits_path, list(dict.fromkeys(columns + DETAIL_COLUMNS)), hits)
    write_csv(summary_path, SUMMARY_COLUMNS, summary)
    if old_cluster_csv:
        with old_cluster_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "Ligand_ID" not in (reader.fieldnames or []):
                raise ValueError(f"{old_cluster_csv}: missing Ligand_ID column")
            old_ids = {row["Ligand_ID"] for row in reader}
        write_csv(
            overlap_path,
            ["Ligand_ID", "Scaffold", "Score", "In_Old_Top"],
            (
                {
                    "Ligand_ID": row["Ligand_ID"],
                    "Scaffold": row["Scaffold"],
                    "Score": row[score_column],
                    "In_Old_Top": "yes" if row["Ligand_ID"] in old_ids else "no",
                }
                for row in hits
            ),
        )
    print(f"Selected {len(hits):,} ligands across {len(summary):,} input scaffolds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Single-target CSV ranked by decreasing score")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=2000)
    parser.add_argument("--output-limit", type=int)
    parser.add_argument("--scaffold-mode", choices=["murcko", "generic"], default="murcko")
    parser.add_argument("--old-cluster-csv", type=Path, help="Optional prior selection for ligand-ID overlap")
    args = parser.parse_args()
    if args.top_n < 1 or (args.output_limit is not None and args.output_limit < 1):
        parser.error("Use positive values for --top-n and --output-limit")
    RDLogger.DisableLog("rdApp.*")
    try:
        cluster_top_hits(
            args.input, args.output_dir, args.top_n, args.output_limit, args.scaffold_mode, args.old_cluster_csv
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
