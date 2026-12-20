import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SPLITS = ("train", "validation", "test")


def load_splits(embeddings_path, manifest_path):
    with np.load(embeddings_path, allow_pickle=False) as data:
        ids = data["ids"].astype(str)
        features = data["fingerprints"].astype(np.float32)
        labels = data["labels"]

    if ids.ndim != 1 or ids.size == 0 or len(set(ids)) != len(ids):
        raise ValueError("The embedding IDs must form a nonempty list of unique IDs.")
    if features.ndim != 2 or features.shape[0] != len(ids) or features.shape[1] == 0:
        raise ValueError("The archive must contain one fingerprint vector per ID.")
    if not np.isfinite(features).all():
        raise ValueError("The fingerprints contain nonfinite values.")
    if labels.shape != ids.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("Each ID must have a label of 0 (non-AMP) or 1 (AMP).")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("version") != 1:
        raise ValueError("Unsupported dataset manifest version.")
    assignments = {}
    group_splits = {}
    seen = set()
    for row in manifest["records"]:
        peptide_id = row["id"]
        if peptide_id in seen:
            raise ValueError(f"Duplicate manifest ID: {peptide_id}")
        seen.add(peptide_id)
        if row["exclusion"] is not None:
            if row["split"] is not None:
                raise ValueError(f"The manifest assigns an excluded ID: {peptide_id}")
            continue
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"Invalid split for {peptide_id}")
        if group_splits.setdefault(row["group"], split) != split:
            raise ValueError("A sequence group appears in more than one split.")
        assignments[peptide_id] = split

    assigned = np.array([assignments.get(peptide_id, "") for peptide_id in ids])
    print(f"Embedding rows outside eligible manifest records: {sum(assigned == '')}")
    result = {}
    for split in SPLITS:
        mask = assigned == split
        split_labels = labels[mask].astype(np.float32)
        total = sum(value == split for value in assignments.values())
        count = len(split_labels)
        positives = int(split_labels.sum())
        if positives == 0 or positives == count:
            raise ValueError(f"The {split} split must contain both AMP and non-AMP labels.")
        print(f"{split}: {count}/{total} manifest IDs, {positives} AMP, {count - positives} non-AMP")
        result[split] = ids[mask], features[mask], split_labels
    return result


def make_model(input_dim, hidden_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(hidden_dim, 1),
        nn.Flatten(start_dim=0),
    )


def make_loader(split, batch_size, shuffle=False):
    _, features, labels = split
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total = 0.0
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(features), labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * labels.numel()
    return total / len(loader.dataset)


def classification_metrics(labels, probabilities):
    expected = labels == 1
    predictions = probabilities >= 0.5
    tp = int((predictions & expected).sum())
    tn = int((~predictions & ~expected).sum())
    fp = int((predictions & ~expected).sum())
    fn = int((~predictions & expected).sum())
    return {
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
    }


@torch.inference_mode()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total = 0.0
    labels_out, probabilities_out = [], []
    for features, labels in loader:
        logits = model(features.to(device))
        total += loss_fn(logits, labels.to(device)).item() * labels.numel()
        labels_out.append(labels.numpy())
        probabilities_out.append(logits.sigmoid().cpu().numpy())
    labels = np.concatenate(labels_out)
    probabilities = np.concatenate(probabilities_out)
    metrics = classification_metrics(labels, probabilities)
    metrics["loss"] = total / len(labels)
    return metrics, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", help="NPZ file exported by make_umap.py.")
    parser.add_argument("--manifest", default="dataset_manifest.json")
    parser.add_argument("--output-directory", type=Path, default=Path("amp_classifier"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_dim) < 1:
        parser.error("Epochs, batch size, and hidden dimension must be positive.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("The learning rate must be finite and positive.")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    splits = load_splits(args.embeddings, args.manifest)
    args.output_directory.mkdir(parents=True, exist_ok=False)
    checkpoint_path = args.output_directory / "best.pt"
    temporary_checkpoint = checkpoint_path.with_suffix(".tmp")
    loaders = {
        split: make_loader(data, args.batch_size, shuffle=(split == "train"))
        for split, data in splits.items()
    }

    input_dim = splits["train"][1].shape[1]
    model = make_model(input_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, loaders["train"], optimizer, loss_fn, device)
        validation, _ = evaluate(model, loaders["validation"], loss_fn, device)
        val_loss = validation["loss"]
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Validation loss is nonfinite at epoch {epoch}.")
        print(
            f"Epoch {epoch:03d} | Train loss {train_loss:.5f} | Val loss {val_loss:.5f} | "
            f"Val balanced accuracy {validation['balanced_accuracy']:.3f}",
            flush=True,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "input_dim": input_dim,
                "hidden_dim": args.hidden_dim,
                "validation_metrics": validation,
            }, temporary_checkpoint)
            temporary_checkpoint.replace(checkpoint_path)

    best = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test, probabilities = evaluate(model, loaders["test"], loss_fn, device)
    ids, _, labels = splits["test"]
    with (args.output_directory / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "label", "prediction", "amp_probability"])
        for peptide_id, label, probability in zip(ids, labels, probabilities):
            writer.writerow([peptide_id, int(label), int(probability >= 0.5), f"{probability:.8f}"])
    print(f"Best checkpoint: {checkpoint_path} (epoch {best['epoch']})")
    print(json.dumps({"test": test}, indent=2))


if __name__ == "__main__":
    main()

