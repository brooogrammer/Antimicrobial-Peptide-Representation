# Antimicrobial Peptide Structural Representation Learning

## Project Overview

This project uses deep learning to learn structural representations of antimicrobial peptides (AMPs). It converts three-dimensional protein structures into contact maps and trains a neural network to generate compact structural fingerprints.

The learned fingerprints can be used to compare peptide structures, retrieve structurally similar peptides, evaluate structural relationships, and visualize patterns in antimicrobial peptide datasets.

## Software Requirements

The project requires:

- Python 3.10 or newer
- PyTorch
- NumPy
- SciPy
- pandas
- scikit-learn
- Matplotlib
- UMAP-learn
- TMtools
- openpyxl

TM-align must also be available for structural alignment and TM-score calculations.

A CUDA-compatible NVIDIA GPU is recommended for faster model training, but CPU execution is supported.

## Environment Setup

### 1. Clone the Repository

```bash
git clone https://github.com/brooogrammer/Antimicrobial-Peptide-Representation.git
cd Antimicrobial-Peptide-Representation
```

### 2. Create a Python Environment

Using Conda:

```bash
conda create -n amp-research python=3.10
conda activate amp-research
```

Alternatively, using Python's built-in virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Install the required Python packages:

```bash
pip install torch numpy scipy pandas scikit-learn matplotlib umap-learn tmtools openpyxl
```

For GPU acceleration, install the appropriate PyTorch version for your CUDA environment.

## Running the Project

The project is operated through Python command-line scripts. It does not currently include a graphical user interface.

### 1. Generate the PDB Dataset

Run `peptide_data.py` to prepare the peptide dataset and generate the corresponding PDB structure files.

```bash
python peptide_data.py
```

The generated structures are stored in the `pdbs/` directory.

This step must be completed before calculating structural similarity scores or training the model.

### 2. Generate Structural Similarity Scores

Calculate TM-scores between the generated peptide structures:

```bash
python make_tm_scores.py
```

The generated structural similarity data is stored in the `tm_scores/` directory.

### 3. Train the Model

Start model training:

```bash
python train.py
```

The model processes the PDB structures, generates contact maps, and learns 32-dimensional structural fingerprints using TM-score-based supervision.

Training checkpoints are saved in:

```text
checkpoints_contactgan_deepfold/
```

### 4. Compare Two Peptides

Compare the learned structural representations of two peptide structures:

```bash
python compare_peptides.py \
    checkpoints_contactgan_deepfold/best.pt \
    peptide_001.pdb \
    peptide_002.pdb
```

The script calculates fingerprint similarity and compares the structures using TM-score.

### 5. Evaluate the Learned Embeddings

Evaluate how well the learned fingerprints represent structural similarity:

```bash
python evaluate_embeddings.py \
    checkpoints_contactgan_deepfold/best.pt \
    pdbs \
    --output_json eval.json
```

The evaluation includes correlation between embedding similarity and TM-score, classification performance, and retrieval metrics.

### 6. Evaluate Structural Retrieval

Compare fingerprint-based retrieval with baseline approaches:

```bash
python retrieval_eval.py \
    checkpoints_contactgan_deepfold/best.pt \
    --pdb-directory pdbs \
    --tm-names tm_scores/names.json
```

The evaluation compares retrieval based on peptide length, raw contact maps, and learned structural fingerprints.

Results are saved in the `retrieval_results/` directory.

### 7. Visualize the Embeddings

Generate a two-dimensional UMAP visualization of the learned peptide representations:

```bash
python make_umap.py \
    checkpoints_contactgan_deepfold/best.pt \
    --pdb-directory pdbs \
    --output umap_amp.png
```

The script generates a visualization of the structural embedding space and saves the resulting image as `umap_amp.png`.

## Repository Structure

```text
.
├── AMPSorter&BioToxiPept dataset.xlsx
├── contact_maps.py
├── peptide_data.py
├── models.py
├── train.py
├── make_tm_scores.py
├── compare_peptides.py
├── evaluate_embeddings.py
├── retrieval_eval.py
├── make_umap.py
├── pdbs/
├── tm_scores/
├── checkpoints_contactgan_deepfold/
└── retrieval_results/
```

| File | Purpose |
|---|---|
| `peptide_data.py` | Prepares peptide data and generates PDB structures. |
| `contact_maps.py` | Parses protein structures and generates contact maps. |
| `models.py` | Defines the neural network architecture and learning objectives. |
| `train.py` | Trains the structural fingerprint model. |
| `make_tm_scores.py` | Calculates structural similarity scores. |
| `compare_peptides.py` | Compares two peptide fingerprints. |
| `evaluate_embeddings.py` | Evaluates learned structural representations. |
| `retrieval_eval.py` | Evaluates structural retrieval performance. |
| `make_umap.py` | Generates UMAP embedding visualizations. |

## Contact Map Configuration

Protein structures are converted into fixed-size contact maps using residue coordinates.

Default preprocessing settings:

- Contact-map resolution: 64 × 64
- Contact distance cutoff: 8.0 Å
- Coordinate representation: Cβ atoms, using Cα atoms for glycine

The shared preprocessing implementation in `contact_maps.py` ensures that training and downstream evaluation use consistent contact-map generation.

## Output Files

Depending on the scripts executed, the project generates:

- PDB structure files.
- TM-score files containing structural similarity measurements.
- Model checkpoints containing trained network parameters.
- Evaluation results and retrieval metrics.
- CSV files containing individual retrieval results.
- UMAP visualizations of peptide embeddings.
- NumPy files containing learned embeddings and associated metadata.
