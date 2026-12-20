"""Create and read the fixed dataset manifest."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


SPLITS = ("train", "validation", "test")


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def build_manifest(pdb_directory, tm_names, seed):
    import numpy as np
    from contact_maps import parse_contact_coordinates
    from make_tm_scores import parse_longest_chain

    root = Path(pdb_directory)
    if not root.is_dir():
        raise ValueError(f"PDB directory does not exist: {root}")
    names_bytes = Path(tm_names).read_bytes()
    names = json.loads(names_bytes)
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("TM-score names must be a list of strings.")
    known = set(names)
    if len(known) != len(names):
        raise ValueError("TM-score names contain duplicate IDs.")

    files = {path.stem: path for path in root.glob("*.pdb") if path.is_file()}
    records = []
    for peptide_id in sorted(known | files.keys()):
        path = files.get(peptide_id)
        record = {"id": peptide_id, "split": None, "exclusion": None}
        if path is None:
            record["exclusion"] = "missing_pdb"
        else:
            record["file"] = path.name
            record["pdb_sha256"] = file_digest(path)
            if peptide_id not in known:
                record["exclusion"] = "missing_tm_id"
            else:
                structure = parse_longest_chain(path)
                contacts = parse_contact_coordinates(path)
                if structure is None or contacts is None:
                    record["exclusion"] = "invalid_pdb"
                elif not np.isfinite(structure[0]).all() or not bool(contacts[1].isfinite().all()):
                    record["exclusion"] = "nonfinite_coordinates"
                else:
                    sequence = structure[1]
                    record["length"] = len(sequence)
                    record["group"] = sha256(sequence.encode("ascii")).hexdigest()
        records.append(record)

    groups = sorted(
        {row["group"] for row in records if row["exclusion"] is None},
        key=lambda group: (sha256(f"{seed}:{group}".encode("ascii")).digest(), group),
    )
    if len(groups) < 3:
        raise ValueError("At least three eligible sequence groups are required.")
    held_out_count = max(1, len(groups) // 10)
    train_count = len(groups) - 2 * held_out_count
    assignments = {}
    for split, group_list in zip(SPLITS, (
        groups[:train_count], groups[train_count:-held_out_count], groups[-held_out_count:]
    )):
        assignments.update(dict.fromkeys(group_list, split))

    for row in records:
        if row["exclusion"] is None:
            row["split"] = assignments[row["group"]]
    exclusions = Counter(row["exclusion"] for row in records if row["exclusion"])
    return {
        "version": 1,
        "seed": seed,
        "grouping": "exact_sequence_from_longest_ca_chain",
        "tm_names_sha256": sha256(names_bytes).hexdigest(),
        "split_counts": {
            split: {
                "peptides": sum(row["split"] == split for row in records),
                "groups": sum(value == split for value in assignments.values()),
            }
            for split in SPLITS
        },
        "exclusion_counts": dict(exclusions),
        "records": records,
    }


def read_split(pdb_directory, manifest_path, split, *, tm_names=None):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest["version"] != 1:
        raise ValueError("Unsupported dataset manifest version.")
    if tm_names is not None and file_digest(tm_names) != manifest["tm_names_sha256"]:
        raise ValueError("The TM-score names file differs from the manifest.")

    paths = []
    seen = set()
    group_splits = {}
    for row in manifest["records"]:
        peptide_id = row["id"]
        if peptide_id in seen:
            raise ValueError(f"Duplicate manifest ID: {peptide_id}")
        seen.add(peptide_id)
        if row["exclusion"] is not None:
            if row["split"] is not None:
                raise ValueError(f"The manifest assigns an excluded ID: {peptide_id}")
            continue
        assigned = row["split"]
        if assigned not in SPLITS:
            raise ValueError(f"Invalid split for {peptide_id}")
        if group_splits.setdefault(row["group"], assigned) != assigned:
            raise ValueError("A sequence group appears in more than one split.")
        if assigned != split:
            continue
        filename = row["file"]
        if Path(filename).name != filename or filename != f"{peptide_id}.pdb":
            raise ValueError(f"Invalid PDB filename for {peptide_id}")
        path = Path(pdb_directory) / filename
        if file_digest(path) != row["pdb_sha256"]:
            raise ValueError(f"The PDB file differs from the manifest: {path}")
        paths.append(path)
    if not paths:
        raise ValueError(f"The manifest has no files for split: {split}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-directory", default="pdbs")
    parser.add_argument("--tm-names", default="tm_scores/names.json")
    parser.add_argument("--output", default="dataset_manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        parser.error(f"The manifest already exists: {output}")
    manifest = build_manifest(args.pdb_directory, args.tm_names, args.seed)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "split_counts": manifest["split_counts"],
        "exclusion_counts": manifest["exclusion_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
