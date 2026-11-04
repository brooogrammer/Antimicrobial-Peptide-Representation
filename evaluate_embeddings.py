import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tmtools import tm_align

if __package__:
    from .models import ContactGANFingerprintNet, clear_diagonal, symmetrize_map
    from .train import parse_contact_coordinates
    from .make_tm_scores import parse_longest_chain
else:
    from models import ContactGANFingerprintNet, clear_diagonal, symmetrize_map
    from train import parse_contact_coordinates
    from make_tm_scores import parse_longest_chain

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(iterable, **kwargs):
        return iterable


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_config = checkpoint["model_config"]
    training_config = checkpoint["training_config"]

    model = ContactGANFingerprintNet(
        input_channels=model_config["input_channels"],
        feature_channels=model_config["feature_channels"],
        residual_blocks=model_config["residual_blocks"],
        dropout_p=model_config["dropout_p"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, training_config


def load_peptide(pdb_path, map_size, cutoff):
    """Return (contact_map, structure) for one PDB, or None if parsing fails."""
    parsed_contacts = parse_contact_coordinates(str(pdb_path))
    parsed_structure = parse_longest_chain(Path(pdb_path))
    if parsed_contacts is None or parsed_structure is None:
        return None

    _, coordinates = parsed_contacts
    distances = torch.cdist(coordinates, coordinates, p=2)
    contact_map = (distances <= cutoff).float()
    contact_map.fill_diagonal_(0.0)
    contact_map = F.interpolate(
        contact_map[None, None], size=(map_size, map_size), mode="nearest"
    )
    contact_map = clear_diagonal(symmetrize_map(contact_map))
    return contact_map, parsed_structure


def compute_embeddings(model, contact_maps, device, batch_size):
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(contact_maps), batch_size):
            batch = torch.cat(contact_maps[start:start + batch_size], dim=0).to(device)
            chunks.append(model.encode(batch).cpu())
    embeddings = torch.cat(chunks, dim=0)
    return F.normalize(embeddings.flatten(1), dim=1)


def pairwise_tm_matrix(structures):
    """Symmetric TM-score matrix (mean of both normalizations)."""
    n = len(structures)
    tm = np.eye(n, dtype=np.float64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for i, j in tqdm(pairs, desc="TM-align"):
        coords1, seq1 = structures[i]
        coords2, seq2 = structures[j]
        result = tm_align(coords1, coords2, seq1, seq2)
        score = (float(result.tm_norm_chain1) + float(result.tm_norm_chain2)) / 2.0
        tm[i, j] = tm[j, i] = score
    return tm


def rank_data(x):
    """Ranks with ties averaged (1-based)."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts)
    average_rank = (cumulative - counts + 1 + cumulative) / 2.0
    return average_rank[inverse]


def pearson(x, y):
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(rank_data(x), rank_data(y))


def roc_auc(scores, labels):
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rank_data(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, labels):
    labels = labels.astype(bool)
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    hits = labels[order]
    precision_at_hit = np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)
    return float(precision_at_hit.mean())


def retrieval_metrics(cos, tm, threshold, ks):
    """For each query, rank other peptides by cosine and check TM of the results."""
    n = cos.shape[0]
    cos = cos.copy()
    tm_other = tm.copy()
    np.fill_diagonal(cos, -np.inf)
    np.fill_diagonal(tm_other, -np.inf)

    order = np.argsort(-cos, axis=1)[:, : max(ks)]
    top1_tm = tm[np.arange(n), order[:, 0]]
    oracle_tm = tm_other.max(axis=1)

    off_diag = ~np.eye(n, dtype=bool)
    random_tm = float(tm[off_diag].mean())

    has_positive = (tm_other >= threshold).any(axis=1)
    metrics = {
        "top1_neighbor_mean_tm": float(top1_tm.mean()),
        "oracle_best_neighbor_mean_tm": float(oracle_tm.mean()),
        "random_pair_mean_tm": random_tm,
        "top1_tm_fraction_of_oracle": float(top1_tm.mean() / oracle_tm.mean()),
    }
    for k in ks:
        topk_tm = np.take_along_axis(tm, order[:, :k], axis=1)
        metrics[f"precision_at_{k}"] = float((topk_tm >= threshold).mean())
        if has_positive.any():
            metrics[f"hit_rate_at_{k}"] = float(
                (topk_tm[has_positive] >= threshold).any(axis=1).mean()
            )
        else:
            metrics[f"hit_rate_at_{k}"] = float("nan")
    metrics["queries_with_a_similar_partner"] = int(has_positive.sum())
    return metrics


def evaluate(checkpoint, pdb_dir, device, max_structures, tm_threshold,
             batch_size, seed, ks, pairs_csv=None):
    model, training_config = load_model(checkpoint, device)
    map_size = training_config["map_size"]
    cutoff = training_config["contact_cutoff_angstrom"]

    pdb_paths = sorted(Path(pdb_dir).rglob("*.pdb"))
    if not pdb_paths:
        raise ValueError(f"No .pdb files found in {pdb_dir}")
    random.Random(seed).shuffle(pdb_paths)

    names, contact_maps, structures = [], [], []
    for path in pdb_paths:
        if len(names) >= max_structures:
            break
        loaded = load_peptide(path, map_size, cutoff)
        if loaded is None:
            print(f"Skipping unparseable file: {path}")
            continue
        names.append(path.name)
        contact_maps.append(loaded[0])
        structures.append(loaded[1])

    n = len(names)
    if n < 3:
        raise ValueError("Need at least 3 valid structures to evaluate.")
    print(f"Evaluating {n} peptides ({n * (n - 1) // 2} pairs)")

    embeddings = compute_embeddings(model, contact_maps, device, batch_size)
    cos_matrix = (embeddings @ embeddings.T).numpy().astype(np.float64)
    tm_matrix = pairwise_tm_matrix(structures)

    iu = np.triu_indices(n, k=1)
    cos_pairs = cos_matrix[iu]
    tm_pairs = tm_matrix[iu]
    similar = tm_pairs >= tm_threshold

    results = {
        "num_peptides": n,
        "num_pairs": int(len(cos_pairs)),
        "tm_threshold": tm_threshold,
        "fraction_similar_pairs": float(similar.mean()),
        "correlation": {
            "pearson": pearson(cos_pairs, tm_pairs),
            "spearman": spearman(cos_pairs, tm_pairs),
        },
        "classification": {
            "roc_auc": roc_auc(cos_pairs, similar),
            "average_precision": average_precision(cos_pairs, similar),
            "random_ap_baseline": float(similar.mean()),
        },
        "cosine_summary": {
            "mean_cosine_similar_pairs": float(cos_pairs[similar].mean()) if similar.any() else float("nan"),
            "mean_cosine_dissimilar_pairs": float(cos_pairs[~similar].mean()) if (~similar).any() else float("nan"),
            "all_pairs_mean": float(cos_pairs.mean()),
            "all_pairs_std": float(cos_pairs.std()),
        },
        "retrieval": retrieval_metrics(cos_matrix, tm_matrix, tm_threshold, ks),
    }
    summary = results["cosine_summary"]
    summary["gap_similar_minus_dissimilar"] = (
        summary["mean_cosine_similar_pairs"] - summary["mean_cosine_dissimilar_pairs"]
    )

    # Mean cosine inside TM bins shows whether similarity rises with TM-score.
    bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001]
    bin_stats = []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (tm_pairs >= low) & (tm_pairs < high)
        bin_stats.append({
            "tm_range": f"{low:.1f}-{min(high, 1.0):.1f}",
            "count": int(mask.sum()),
            "mean_cosine": float(cos_pairs[mask].mean()) if mask.any() else None,
        })
    results["mean_cosine_by_tm_bin"] = bin_stats

    if pairs_csv:
        with open(pairs_csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["peptide_1", "peptide_2", "cosine_similarity", "tm_score"])
            for i, j, c, t in zip(iu[0], iu[1], cos_pairs, tm_pairs):
                writer.writerow([names[i], names[j], f"{c:.6f}", f"{t:.6f}"])

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Check whether embedding cosine similarity tracks TM-score."
    )
    parser.add_argument("checkpoint")
    parser.add_argument("pdb_dir", help="Folder with peptide .pdb files")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max_structures", type=int, default=150,
                        help="Random subset size. Pairs grow with the square of this.")
    parser.add_argument("--tm_threshold", type=float, default=0.5,
                        help="TM-score at or above this counts as structurally similar.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--top_k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--pairs_csv", default=None,
                        help="Optional CSV with every pair's cosine and TM-score.")
    args = parser.parse_args()

    results = evaluate(
        args.checkpoint,
        args.pdb_dir,
        args.device,
        args.max_structures,
        args.tm_threshold,
        args.batch_size,
        args.seed,
        sorted(set(args.top_k)),
        pairs_csv=args.pairs_csv,
    )

    print(json.dumps(results, indent=2))
    if args.output_json:
        with open(args.output_json, "w") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
