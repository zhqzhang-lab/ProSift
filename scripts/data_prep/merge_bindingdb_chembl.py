"""Merge BindingDB and ChEMBL positive pairs, giving BindingDB precedence."""

import argparse
import csv
from pathlib import Path

BINDINGDB_COLUMNS = ("BindingDB_id", "inhibitor", "uniprot_id", "sequence")
CHEMBL_COLUMNS = ("compound_chembl_id", "canonical_smiles", "target_chembl_id", "protein_sequence")


def append_rows(path, columns, writer, seen):
    written = skipped = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            row = [record[column] for column in columns]
            key = (row[1].strip(), row[3].strip())
            if key in seen:
                skipped += 1
            else:
                seen.add(key)
                writer.writerow(row)
                written += 1
    return written, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindingdb-csv", type=Path, required=True)
    parser.add_argument("--chembl-csv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()
    if args.out_csv.resolve() in {args.bindingdb_csv.resolve(), args.chembl_csv.resolve()}:
        parser.error("Input and output paths must be distinct")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with args.out_csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(BINDINGDB_COLUMNS)
        for name, path, columns in (
            ("BindingDB", args.bindingdb_csv, BINDINGDB_COLUMNS),
            ("ChEMBL", args.chembl_csv, CHEMBL_COLUMNS),
        ):
            written, skipped = append_rows(path, columns, writer, seen)
            print(f"{name}: wrote {written:,} rows, skipped {skipped:,} duplicates")
    print(f"Wrote {len(seen):,} unique pairs to {args.out_csv}")


if __name__ == "__main__":
    main()
