# ProSift

ProSift is a protein–ligand retrieval model for sequence-based virtual screening.
It projects ESM-2 protein features and a gated fusion of ChemBERTa ligand features
and Morgan fingerprints into a shared 256-dimensional space. Training uses
protein-specific anchored negatives. Screening ranks candidates by cosine
similarity and can reuse a precomputed ligand library across targets.

## Repository structure

| Path | Contents |
| --- | --- |
| `prosift/` | Model, input encoders, anchored dataset, and screening metrics |
| `scripts/data_prep/` | BindingDB preprocessing, ChEMBL merge, negative mining, and benchmark-overlap filters |
| `scripts/train/` | Frozen-backbone feature caching and ProSift training |
| `scripts/benchmark/` | DUD-E, DUD-AD, DEKOIS 2.0, and LIT-PCBA screening and evaluation |
| `scripts/inference/` | Cold and warm screening, ligand precomputation, and scaffold clustering |
| `examples/` | A 345-residue human OGG1 FASTA and ten example ligands |
| `tests/` | Model, windowing, metrics, and CLI smoke tests |

## Installation

Run the examples from the repository root. Python 3.11 is recommended.

```bash
conda create -n prosift python=3.11 pip
conda activate prosift
python -m pip install -r requirements.txt
```

For GPU runs, install a CUDA-enabled PyTorch build for your platform. Commands that
accept `--device` default to CUDA when available and also accept `cpu`, `cuda`,
or `cuda:N`. CPU runs can reduce the batch sizes to fit available memory.
[PyTorch installation instructions](https://pytorch.org/get-started/locally/)

Anchored negative mining also uses FAISS. Install the CPU wheel with
`python -m pip install faiss-cpu`, or install a CUDA build with binary GPU
index support and use `--index-device cuda`. The homology filter uses the
MMseqs2 command-line executable. Install it on `PATH` or pass its location via
`--mmseqs`. [FAISS installation](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md),
[MMseqs2 installation](https://github.com/soedinglab/MMseqs2#installation)

### Pretrained models & weights layout

ProSift requires **three** model weights. The trained ProSift dual-tower checkpoint (`weights/prosift.pth`, ~13 MB) is **included directly in this repository**, while the two large pretrained backbones are downloaded from Hugging Face (and ignored in `.gitignore` under `weights/*` except `weights/prosift.pth`):

| Component | Source / Download | Local Path | Notes |
| --- | --- | --- | --- |
| **ProSift checkpoint (dual-tower head)** | Included in repository | `weights/prosift.pth` | Ready to use out of the box (`~13 MB`) |
| **ESM-2 (protein backbone, 1,280-d)** | [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D) | `weights/esm2_t33_650M_UR50D/` | Auto-downloads from Hugging Face when online; download locally for offline servers |
| **ChemBERTa (ligand backbone, 768-d)** | [DeepChem/ChemBERTa-100M-MLM](https://huggingface.co/DeepChem/ChemBERTa-100M-MLM) | `weights/ChemBERTa-100M-MLM/` | Auto-downloads from Hugging Face when online; download locally for offline servers |

Recommended directory structure (with optional local copies of the two backbones):

```text
ProSift/
└── weights/
    ├── prosift.pth                 # Included in this repo (~13 MB)
    ├── esm2_t33_650M_UR50D/        # Optional local ESM-2 directory (config.json, vocab.txt, pytorch_model.bin, ...)
    └── ChemBERTa-100M-MLM/         # Optional local ChemBERTa directory (config.json, tokenizer.json, model.safetensors, ...)
```

- **Online mode (default)**: `--esm-model` and `--chemberta-model` default to their Hugging Face IDs and download automatically; simply pass `--checkpoint weights/prosift.pth`.
- **Offline / local mode**: Pass local directories explicitly, e.g. `--checkpoint weights/prosift.pth --esm-model weights/esm2_t33_650M_UR50D --chemberta-model weights/ChemBERTa-100M-MLM`. Precomputation loads ChemBERTa + ProSift; warm screening loads ESM-2 + ProSift.

## Data preparation

### 1. Extract and merge positive pairs

Use a BindingDB bulk TSV with the column order expected by the preprocessing
script. It reads the interaction ID, ligand SMILES, IC50, Kd, target sequence,
and UniProt ID. The reference filters use affinity below 5,000 nM, molecular
weight at most 500 Da, and sequence length at most 1,024 residues. Rows are
deduplicated by canonical isomeric SMILES and UniProt ID.

Provide a ChEMBL positive-pair CSV with `compound_chembl_id`, `canonical_smiles`,
`target_chembl_id`, and `protein_sequence`. The merge deduplicates by SMILES
and sequence, with BindingDB rows taking precedence.

```bash
python scripts/data_prep/preprocess_bindingdb.py \
  --input-tsv data/BindingDB_All.tsv --out-csv data/bindingdb_positives.csv

python scripts/data_prep/merge_bindingdb_chembl.py \
  --bindingdb-csv data/bindingdb_positives.csv \
  --chembl-csv data/chembl_positive_pairs.csv --out-csv data/positives.csv
```

### 2. Split by protein and mine anchored negatives

Keep each protein sequence in one split. Use your study's split assignments or
the reproducible example below, which holds out approximately 10% of distinct
sequences. This example uses exact sequence grouping. Supply a homology-based
split when the study requires validation on nonhomologous proteins.

```bash
python - <<'PY'
import csv
import random
from pathlib import Path

source = Path("data/positives.csv")
with source.open(newline="", encoding="utf-8") as handle:
    sequences = sorted({row["sequence"] for row in csv.DictReader(handle) if row["sequence"].strip()})
if len(sequences) < 2:
    raise ValueError("At least two distinct proteins are needed")
rng = random.Random(42)
validation = set(rng.sample(sequences, max(1, round(len(sequences) * 0.1))))

with (
    source.open(newline="", encoding="utf-8") as handle,
    Path("data/train_positives.csv").open("w", newline="", encoding="utf-8") as train,
    Path("data/val_positives.csv").open("w", newline="", encoding="utf-8") as val,
):
    reader = csv.DictReader(handle)
    train_writer, val_writer = [csv.DictWriter(stream, reader.fieldnames) for stream in (train, val)]
    train_writer.writeheader()
    val_writer.writeheader()
    for row in reader:
        if row["sequence"].strip():
            (val_writer if row["sequence"] in validation else train_writer).writerow(row)
PY

for split in train val; do
  python scripts/data_prep/build_anchored_negatives.py \
    --input-csv "data/${split}_positives.csv" --zinc-root data/zinc \
    --out-dir "data/anchored/$split" --index-device auto
done
```

The miner searches ZINC `.smi` shards with a FAISS binary index and uses
radius-2, 1,024-bit Morgan fingerprints. Per anchor it selects up to 50 ZINC
neighbors with Tanimoto similarity in `[0.4, 0.8]`, up to 50 cross-target
positives with similarity below `0.6`, then pads toward 100 with ZINC
candidates below `0.4`. Pools may be smaller when eligible molecules are
scarce. Each `protein_*` folder contains `protein.txt`, `positives.csv`, and
`negatives.csv`. Negative rows carry their positive anchor in `source_pos`.
Both ligand tables carry `inhibitor` SMILES and a `fingerprint` bitstring.

### 3. Apply benchmark overlap filters

Use FASTA and candidate inputs for the benchmark being held out. MMseqs2 uses
local alignments with an E-value cutoff of `0.001` and moves matching protein
folders to the given exclusion directory. Work on a copy of the split if you
need to retain the original layout.

```bash
python scripts/data_prep/filter_protein_homology.py \
  --train-dir data/anchored/train --benchmark-fasta data/dude/targets.fasta \
  --excluded-dir data/excluded/dude

python scripts/data_prep/filter_ligand_tanimoto.py \
  --train-dir data/anchored/train --benchmark-dir data/dude/candidates \
  --out-dir data/tanimoto/train --threshold 0.3

python scripts/data_prep/filter_ligand_scaffold.py \
  --train-dir data/anchored/train --benchmark-dir data/dude/candidates \
  --out-dir data/scaffold/train
```

The Tanimoto filter retains rows whose maximum similarity to a benchmark
active is below the cutoff. The scaffold filter removes rows sharing a generic
Murcko scaffold with a benchmark active. Both ligand filters write new dataset
directories. Choose the resulting split directory that matches the protocol.
Apply the same filters to the validation split when required by that protocol.

## Training

```bash
python scripts/train/train.py \
  --train-dir data/tanimoto/train --val-dir data/anchored/val \
  --cache-dir results/feature_cache --out-dir weights/trained \
  --epochs 10 --batch-size 512 --lr 1e-4 --device auto
```

Training caches frozen ESM-2 and ChemBERTa features and fits the ProSift
projection and fusion layers with hard-negative InfoNCE. The training encoder
uses the original 1,024-token ESM-2 truncation, including special tokens.
Negative draws are dynamic during training and deterministic during validation.
A pool smaller than `--num-negatives` is sampled with replacement. Both
training and validation use the final partial batch. Training writes
`best.pth` by validation mean reciprocal rank, `last.pth` at the end, and
`training.log` in the output directory.

## Benchmark evaluation

All four benchmark adapters use the same curated input format. For each
target identifier in `targets.fasta`, provide
`candidates/<target_id>/candidates.csv` with `Ligand_ID`, `SMILES`, and
`Is_Active`. Use a Boolean or 0/1 label. An optional `fingerprint` column
supplies the 1,024-bit Morgan fingerprints as text. When absent, ProSift
computes the fingerprints from SMILES. The first field in each FASTA header
must match the directory name, including capitalization.

```bash
python scripts/benchmark/screen_benchmark.py \
  --benchmark-name DUD-E --fasta data/dude/targets.fasta \
  --candidates-dir data/dude/candidates --checkpoint weights/prosift.pth \
  --out-csv results/dude.csv --truncate-1024

python scripts/benchmark/screen_benchmark.py \
  --benchmark-name DUD-AD --fasta data/dudad/targets.fasta \
  --candidates-dir data/dudad/candidates --checkpoint weights/prosift.pth \
  --out-csv results/dudad.csv --truncate-1024

python scripts/benchmark/screen_benchmark.py \
  --benchmark-name 'DEKOIS 2.0' --fasta data/dekois2/targets.fasta \
  --candidates-dir data/dekois2/candidates --checkpoint weights/prosift.pth \
  --out-csv results/dekois2.csv --truncate-1024

python scripts/benchmark/screen_benchmark.py \
  --benchmark-name LIT-PCBA --fasta data/lit_pcba/targets.fasta \
  --candidates-dir data/lit_pcba/candidates --checkpoint weights/prosift.pth \
  --out-csv results/lit_pcba.csv

python scripts/benchmark/evaluate_results.py --results-csv results/dude.csv --top-k 0.5 1 5
```

`--truncate-1024` matches the original 1,024-token encoding used in the first
three benchmark scripts. Without it, proteins over 1,022 residues use the
windowed encoder described below. Run each benchmark with the checkpoint
trained for its data-exclusion protocol. Saved results contain `Target_ID`,
`Ligand_ID`, `SMILES`, `Score`, and `Is_Active`. The evaluator reports
target-level AUROC, BEDROC (α = 80.5), and enrichment factors (EF), with macro
means and medians over targets with both labels. EF at a percentage cutoff
uses the floor of that fraction of the library size, with a minimum of one
compound.

## Prospective screening

The target FASTA must contain one protein sequence. Up to 1,022 residues, ESM-2
features are mean-pooled with the attention mask, including special tokens.
Longer sequences use 1,024-residue windows and a final window aligned to the
sequence end. The long-sequence path drops special tokens, averages the
contextual embeddings at overlapping positions, then mean-pools all residues.

### Cold start from SMILES

A whitespace-delimited `.smi` file contains one SMILES per line and an optional
ID in the second field. The example screens ten molecules and writes ranked
hits in descending score order.

```bash
python scripts/inference/screen_library.py \
  --fasta examples/sample_target.fasta --smi examples/sample_ligands.smi \
  --checkpoint weights/prosift.pth --top-k 10 --batch-size 32 \
  --out-csv results/ogg1_cold.csv
```

### Warm start from precomputed ligand embeddings

Precompute once for a fixed checkpoint and ChemBERTa backbone. The `.npy` file
stores one L2-normalized 256-dimensional vector per ligand, rounded to FP16.
The TSV stores `Ligand_ID` and `SMILES` in the same row order. Warm screening
memory-maps the embedding file and scores it in batches.

```bash
python scripts/inference/precompute_ligands.py \
  --smi examples/sample_ligands.smi --checkpoint weights/prosift.pth \
  --out-npy data/library_fp16.npy --out-tsv data/library_meta.tsv

python scripts/inference/screen_library.py \
  --fasta examples/sample_target.fasta --checkpoint weights/prosift.pth \
  --ligand-emb-npy data/library_fp16.npy --ligand-meta-tsv data/library_meta.tsv \
  --top-k 10 --out-csv results/ogg1_warm.csv
```

### Synthetic throughput measurement

```bash
python scripts/inference/screen_library.py \
  --fasta examples/sample_target.fasta --checkpoint weights/prosift.pth \
  --synthetic-n 100000 --batch-size 4096 --device cuda
```

The synthetic run measures generation of pre-featurized ligand inputs,
projection, scoring, and top-hit selection after target encoding.

### Murcko scaffold clustering

```bash
python scripts/inference/cluster_top_hits.py --input results/ogg1_warm.csv \
  --output-dir results/ogg1_scaffolds --top-n 2000 --output-limit 200 \
  --scaffold-mode murcko
```

The script takes the first `--top-n` rows of an already ranked single-target
CSV. It groups cyclic molecules by their Murcko scaffolds and treats acyclic
molecules by canonical SMILES. The reference quotas keep one representative
from families of size 1–2, two from families of size 3–9, and three from
larger families. It reranks the selected molecules globally by score and
applies `--output-limit`. The output directory contains `clustered_hits.csv`
and `scaffold_summary.csv`. Use `--scaffold-mode generic` to group by
generic scaffolds, or pass `--old-cluster-csv` to export ligand-ID overlap
with a prior selection.

## Tests

```bash
python -m unittest discover -s tests -v
PROSIFT_TEST_CHECKPOINT=weights/prosift.pth python -m unittest discover -s tests -v
```

The strict checkpoint test is skipped when `PROSIFT_TEST_CHECKPOINT` is unset
or its file is absent.

## Citation

Publication authors, venue, and DOI will be added when available.

```bibtex
@misc{prosift,
  title = {ProSift},
  note = {Publication citation pending}
}
```

## License

ProSift code is distributed under the [MIT License](LICENSE). Benchmark
datasets and pretrained backbones are distributed by their respective providers.
