"""Retrieval experiment: does the learned fingerprint beat simple baselines?

For each held-out query peptide, three methods pick one neighbor from the same
candidate pool:
  1. length       closest peptide length (ties broken at random, seeded)
  2. contact_map  highest cosine similarity between raw resized contact maps
  3. fingerprint  highest cosine similarity between learned fingerprints
The query itself and any candidate with the same sequence are excluded. Each
chosen pair is scored with TM-align, and the median TM-score is reported.

Queries are the validation split used in train.py (80/20, seed 42). The pool is
the training split.

Example:
  python retrieval_eval.py checkpoints_contactgan_deepfold/best.pt \
      --pdb-directory pdbs --tm-names tm_scores/names.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tmtools import tm_align

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tm_scores import parse_longest_chain  # noqa: E402
from models import ContactGANFingerprintNet, clear_diagonal, symmetrize_map  # noqa: E402
from train import parse_contact_coordinates  # noqa: E402

METHODS = ("length", "contact_map", "fingerprint")
LABELS = {
    "length": "Closest length",
    "contact_map": "Raw contact-map similarity",
    "fingerprint": "Fingerprint similarity",
}

_COORDS: list[np.ndarray] = []
_SEQS: list[str] = []


# --------------------------------------------------------------------------- data
def split_files(pdb_directory: str, names_json: str | None, seed: int):
    """Reproduce the train/validation split in train.py::main."""
    files = sorted(str(p) for p in Path(pdb_directory).glob("*.pdb"))
    if names_json and Path(names_json).exists():
        known = set(json.loads(Path(names_json).read_text()))
        files = [f for f in files if Path(f).stem in known]
    else:
        print("WARNING: no names.json found. The split may differ from training if the "
              "PDB folder holds files that were not in the TM-score set.", flush=True)
    train_files, val_files = train_test_split(files, test_size=0.2, random_state=seed)
    return train_files, val_files


def load_structure(path: str, map_size: int, cutoff: float):
    """Same contact-map recipe as train.py (CB, CA for glycine), sized from the checkpoint."""
    contact = parse_contact_coordinates(path)
    structure = parse_longest_chain(Path(path))
    if contact is None or structure is None:
        return None
    _, xyz = contact
    dist = torch.cdist(xyz, xyz, p=2)
    cmap = (dist <= cutoff).float()
    cmap.fill_diagonal_(0.0)
    cmap = F.interpolate(cmap[None, None], size=(map_size, map_size), mode="nearest")
    cmap = clear_diagonal(symmetrize_map(cmap)).squeeze(0)  # [1, S, S]
    ca, seq = structure
    return cmap.numpy().astype(np.float32), ca, seq


def load_all(files, map_size, cutoff):
    maps, coords, seqs, ids = [], [], [], []
    for i, f in enumerate(files, 1):
        out = load_structure(f, map_size, cutoff)
        if out is None:
            print(f"skip unreadable: {f}", flush=True)
            continue
        maps.append(out[0])
        coords.append(out[1])
        seqs.append(out[2])
        ids.append(Path(f).stem)
        if i % 5000 == 0:
            print(f"  loaded {i}/{len(files)}", flush=True)
    return np.stack(maps), coords, seqs, ids


def load_model(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mc, tc = ckpt["model_config"], ckpt["training_config"]
    model = ContactGANFingerprintNet(
        input_channels=mc["input_channels"],
        feature_channels=mc["feature_channels"],
        residual_blocks=mc["residual_blocks"],
        dropout_p=mc["dropout_p"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, int(tc["map_size"]), float(tc["contact_cutoff_angstrom"])


@torch.no_grad()
def embed(model, maps: np.ndarray, device: str, batch_size: int = 64) -> np.ndarray:
    out = []
    for s in range(0, len(maps), batch_size):
        batch = torch.from_numpy(maps[s:s + batch_size]).to(device)
        out.append(model.encode(batch).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------- retrieval
def l2_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def retrieve(q_len, p_len, q_flat, p_flat, q_fp, p_fp, excluded, seed, chunk=256):
    """Return {method: (neighbor_index, similarity)} arrays over queries.

    `excluded[i]` is the list of pool indices that must not be picked for query i
    (same sequence or same id).
    """
    rng = np.random.default_rng(seed)
    nq, npool = len(q_len), len(p_len)
    p_map = l2_rows(p_flat)
    q_map = l2_rows(q_flat)
    result = {m: (np.zeros(nq, dtype=np.int64), np.zeros(nq, dtype=np.float32)) for m in METHODS}
    pool_sizes = np.zeros(nq, dtype=np.int64)

    for s in range(0, nq, chunk):
        e = min(s + chunk, nq)
        sims = {
            "contact_map": q_map[s:e] @ p_map.T,
            "fingerprint": q_fp[s:e] @ p_fp.T,
        }
        length_gap = np.abs(q_len[s:e, None] - p_len[None, :]).astype(np.float64)
        # Random tie-break: many candidates share the closest length.
        sims["length"] = -(length_gap + rng.random(length_gap.shape) * 0.5)

        for k in range(s, e):
            ex = excluded[k]
            pool_sizes[k] = npool - len(ex)
            for m in METHODS:
                row = sims[m][k - s]
                if len(ex):
                    row[ex] = -np.inf
                j = int(np.argmax(row))
                result[m][0][k] = j
                result[m][1][k] = float(row[j]) if m != "length" else -length_gap[k - s, j]
    return result, pool_sizes


# ------------------------------------------------------------------------ TM-align
def _tm_worker(pair):
    qi, pj = pair
    r = tm_align(_COORDS[qi], _COORDS[pj], _SEQS[qi], _SEQS[pj])
    a, b = float(r.tm_norm_chain1), float(r.tm_norm_chain2)
    return min(max((a + b) / 2.0, 0.0), 1.0)


def score_pairs(pairs, workers):
    if workers <= 1:
        return [_tm_worker(p) for p in pairs]
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        return pool.map(_tm_worker, pairs, chunksize=64)


# ---------------------------------------------------------------------- statistics
def boot_median_ci(x, rng, reps=2000):
    idx = rng.integers(0, len(x), size=(reps, len(x)))
    med = np.median(x[idx], axis=1)
    return np.percentile(med, [2.5, 97.5])


def summarize(tm, pool_sizes, seed):
    rng = np.random.default_rng(seed)
    rows = {}
    for m in METHODS:
        x = tm[m]
        lo, hi = boot_median_ci(x, rng)
        rows[m] = dict(median=float(np.median(x)), lo=float(lo), hi=float(hi),
                       q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)))
    paired = {}
    for other in ("length", "contact_map"):
        d = tm["fingerprint"] - tm[other]
        idx = rng.integers(0, len(d), size=(2000, len(d)))
        lo, hi = np.percentile(np.median(d[idx], axis=1), [2.5, 97.5])
        paired[other] = dict(median_diff=float(np.median(d)), lo=float(lo), hi=float(hi),
                             win=float((d > 0).mean()), tie=float((d == 0).mean()))
    return rows, paired


def write_outputs(out_dir, rows, paired, n_queries, pool_sizes, map_size):
    pmin, pmax = int(pool_sizes.min()), int(pool_sizes.max())
    pool_txt = f"{pmax:,}" if pmin == pmax else f"{pmin:,}--{pmax:,}"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Held-out retrieval. Each query retrieves one neighbor from the same "
        rf"pool of {pool_txt} peptides. TM-score is the mean of the two length-normalized "
        r"TM-align scores. Brackets show a 95\% bootstrap interval for the median.}",
        r"\label{tab:retrieval}",
        r"\begin{tabular}{lc}",
        r"\hline",
        r"Method & Median TM-score \\",
        r"\hline",
    ]
    for m in METHODS:
        r = rows[m]
        lines.append(rf"{LABELS[m]} & {r['median']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] \\")
    lines += [r"\hline",
              rf"\multicolumn{{2}}{{l}}{{Queries: {n_queries:,}. Pool: {pool_txt}.}} \\",
              r"\end{tabular}", r"\end{table}"]
    (out_dir / "retrieval_table.tex").write_text("\n".join(lines) + "\n")

    summary = dict(n_queries=n_queries, pool_size_min=pmin, pool_size_max=pmax,
                   map_size=map_size, methods=rows, paired_fingerprint_minus=paired)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nQueries: {n_queries:,}   Pool size: {pool_txt}")
    for m in METHODS:
        r = rows[m]
        print(f"{LABELS[m]:<28} median {r['median']:.3f}  95% CI [{r['lo']:.3f}, {r['hi']:.3f}]"
              f"  IQR [{r['q1']:.3f}, {r['q3']:.3f}]")
    for o, p in paired.items():
        print(f"fingerprint minus {o:<12} median diff {p['median_diff']:+.3f} "
              f"[{p['lo']:+.3f}, {p['hi']:+.3f}]  fingerprint better on {p['win']:.1%}, "
              f"tied on {p['tie']:.1%}")


# --------------------------------------------------------------------- alignment plot
def plot_alignment(out_dir, qi, pj, qid, pid, q_ca, p_ca, q_seq, p_seq, cos, tm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = tm_align(q_ca, p_ca, q_seq, p_seq)
    moved = q_ca @ r.u.T + r.t  # query superposed onto the neighbor
    fig = plt.figure(figsize=(5.2, 4.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(*moved.T, "-o", color="#d62728", ms=3, lw=1.8, label=f"Query ({len(q_ca)} aa)")
    ax.plot(*p_ca.T, "-o", color="#1f77b4", ms=3, lw=1.8, label=f"Neighbor ({len(p_ca)} aa)")
    ax.set_axis_off()
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Fingerprint cosine {cos:.3f}   TM-score {tm:.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "alignment.png", dpi=300)
    fig.savefig(out_dir / "alignment.pdf")
    plt.close(fig)
    (out_dir / "alignment_info.json").write_text(json.dumps(dict(
        query=qid, neighbor=pid, query_length=len(q_ca), neighbor_length=len(p_ca),
        fingerprint_cosine=cos, tm_score=tm), indent=2))


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--pdb-directory", default="pdbs")
    ap.add_argument("--tm-names", default="tm_scores/names.json")
    ap.add_argument("--output-directory", default="retrieval_results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-queries", type=int, default=None, help="debug only")
    args = ap.parse_args()

    out_dir = Path(args.output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, map_size, cutoff = load_model(args.checkpoint, args.device)
    print(f"Checkpoint map size {map_size}, cutoff {cutoff} A", flush=True)

    train_files, val_files = split_files(args.pdb_directory, args.tm_names, args.seed)
    if args.max_queries:
        val_files = val_files[:args.max_queries]
    print(f"Pool (train): {len(train_files):,}   Queries (validation): {len(val_files):,}", flush=True)

    print("Loading pool...", flush=True)
    p_maps, p_ca, p_seq, p_ids = load_all(train_files, map_size, cutoff)
    print("Loading queries...", flush=True)
    q_maps, q_ca, q_seq, q_ids = load_all(val_files, map_size, cutoff)

    p_fp = embed(model, p_maps, args.device)
    q_fp = embed(model, q_maps, args.device)
    p_len = np.array([len(s) for s in p_seq])
    q_len = np.array([len(s) for s in q_seq])

    # Exclusions: same id or exact same sequence as the query.
    by_seq: dict[str, list[int]] = {}
    for j, s in enumerate(p_seq):
        by_seq.setdefault(s, []).append(j)
    by_id = {pid: j for j, pid in enumerate(p_ids)}
    excluded = []
    for qid, qs in zip(q_ids, q_seq):
        ex = set(by_seq.get(qs, []))
        if qid in by_id:
            ex.add(by_id[qid])
        excluded.append(sorted(ex))
    print(f"Queries with at least one excluded duplicate: {sum(1 for e in excluded if e)}", flush=True)

    res, pool_sizes = retrieve(
        q_len, p_len, q_maps.reshape(len(q_maps), -1), p_maps.reshape(len(p_maps), -1),
        q_fp, p_fp, excluded, args.seed)

    # TM-align on the chosen pairs. Coordinates live in module globals so forked workers share them.
    global _COORDS, _SEQS
    n_pool = len(p_ca)
    _COORDS = list(q_ca) + list(p_ca)
    _SEQS = list(q_seq) + list(p_seq)
    tm = {}
    for m in METHODS:
        pairs = [(i, len(q_ca) + int(res[m][0][i])) for i in range(len(q_ca))]
        print(f"TM-align: {m} ({len(pairs):,} pairs)", flush=True)
        tm[m] = np.array(score_pairs(pairs, args.workers))

    # Per-query table.
    import csv
    with (out_dir / "per_query.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query", "query_length"] + [f"{m}_{c}" for m in METHODS
                                                  for c in ("neighbor", "length", "similarity", "tm")])
        for i in range(len(q_ids)):
            row = [q_ids[i], q_len[i]]
            for m in METHODS:
                j = int(res[m][0][i])
                row += [p_ids[j], p_len[j], f"{res[m][1][i]:.5f}", f"{tm[m][i]:.5f}"]
            w.writerow(row)

    rows, paired = summarize(tm, pool_sizes, args.seed)
    write_outputs(out_dir, rows, paired, len(q_ids), pool_sizes, map_size)

    # Representative example, fixed rule: fingerprint neighbor whose TM-score is closest to the median.
    med = rows["fingerprint"]["median"]
    k = int(np.argmin(np.abs(tm["fingerprint"] - med)))
    j = int(res["fingerprint"][0][k])
    plot_alignment(out_dir, k, j, q_ids[k], p_ids[j], q_ca[k], p_ca[j], q_seq[k], p_seq[j],
                   float(res["fingerprint"][1][k]), float(tm["fingerprint"][k]))
    print(f"\nExample: {q_ids[k]} ({q_len[k]} aa) -> {p_ids[j]} ({p_len[j]} aa), "
          f"cosine {res['fingerprint'][1][k]:.3f}, TM {tm['fingerprint'][k]:.3f} (median {med:.3f})")
    print(f"Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
