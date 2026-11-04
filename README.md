# Antimicrobial Peptide Structure Embeddings

This repo trains a small convolutional network that turns a peptide structure into a 32 number fingerprint. Peptides with similar 3D folds get similar fingerprints. The model is a ContactGAN style ResNet with a DeepFold style ranking loss, trained on contact maps built from PDB files and TM-score labels.

## Install

```
pip install -r requirements.txt
```

## Files

`models.py` has the network and the loss. `make_tm_scores.py` computes TM-scores between structures. `train.py` trains the model. `compare_peptides.py` compares two PDB files. `evaluate_embeddings.py` checks if fingerprint similarity tracks TM-score. `retrieval_eval.py` tests the fingerprint against simple baselines. `make_umap.py` embeds a folder of PDB files and plots a UMAP. `peptide_data.py` and `AMPSorter&BioToxiPept dataset.xlsx` give the peptide ids and AMP labels for the UMAP. `retrieval_results/` holds saved output from `retrieval_eval.py`. `umap_amp_embeddings.npz` holds precomputed embeddings for 31,580 peptides (names, ids, fingerprints, labels, umap).

## 1. Compute TM-scores

Put your PDB files in a folder called `pdbs/`. File names must be unique.

```
python make_tm_scores.py --pdb-directory pdbs --output-directory tm_scores
```

This aligns each structure with its nearest neighbors and some random ones, and saves the scores in `tm_scores/`. You can stop and rerun it, and it will continue where it left off.

## 2. Train

```
python train.py
```

Settings are read from environment variables, for example `EPOCHS=50 BATCH_SIZE=64 python train.py`. The main ones are `PDB_DIRECTORY`, `TM_SCORE_DIRECTORY`, `MAP_SIZE`, `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE` and `CHECKPOINT_DIRECTORY`. Set `RESUME_CHECKPOINT` to continue a run. Checkpoints are saved in `checkpoints_contactgan_deepfold/` as `latest.pt`, `best.pt` and `epoch_XXX.pt`.

## 3. Compare two peptides

```
python compare_peptides.py checkpoints_contactgan_deepfold/best.pt a.pdb b.pdb
```

This prints the cosine similarity of the two fingerprints and the TM-score between the two structures. Add `--device cuda` to use a GPU.

## 4. Evaluate the embeddings

```
python evaluate_embeddings.py checkpoints_contactgan_deepfold/best.pt pdbs --output_json eval.json
```

This takes a random subset of peptides (150 by default), aligns every pair, and reports how well cosine similarity matches TM-score. It prints correlation, ROC AUC, and top-k retrieval numbers. The number of pairs grows with the square of `--max_structures`, so raise it slowly.

## 5. Retrieval test against baselines

```
python retrieval_eval.py checkpoints_contactgan_deepfold/best.pt --pdb-directory pdbs --tm-names tm_scores/names.json
```

Each validation peptide picks one neighbor from the training set in three ways: closest length, raw contact map similarity, and fingerprint similarity. The script scores each pick with TM-align and writes a table, a summary, per query results and an alignment figure to `retrieval_results/`. Run it with the same seed and TM-score names used for training so the split matches.

## 6. Make a UMAP

```
python make_umap.py checkpoints_contactgan_deepfold/best.pt --pdb-directory pdbs --output umap_amp.png
```

The script reads AMP and non-AMP labels from the Excel dataset in this folder. A PDB file is used only if its name matches a peptide id from that dataset. It saves the plot and an `_embeddings.npz` file next to it.

## Get a fingerprint in code

```python
import torch
from models import ContactGANFingerprintNet

ckpt = torch.load("best.pt", map_location="cpu", weights_only=True)
model = ContactGANFingerprintNet(**{k: ckpt["model_config"][k] for k in
    ("input_channels", "feature_channels", "residual_blocks", "dropout_p")})
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# contact_map: tensor of shape [B, 1, map_size, map_size]
fingerprint = model.encode(contact_map)  # shape [B, 32], unit length
```
