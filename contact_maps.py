from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from .models import clear_diagonal, symmetrize_map
except ImportError:
    from models import clear_diagonal, symmetrize_map


def parse_contact_coordinates(path: str | Path) -> tuple[str, torch.Tensor] | None:
    chains: dict[bytes, dict[tuple[bytes, bytes], dict[bytes, tuple[float, float, float]]]] = {}
    order: dict[bytes, list[tuple[bytes, bytes]]] = {}
    try:
        with open(path, "rb") as handle:
            for line in handle:
                if line.startswith(b"ENDMDL"):
                    break
                if not line.startswith((b"ATOM  ", b"HETATM")) or line[16:17] not in (b" ", b"A"):
                    continue
                atom = line[12:16].strip()
                if atom not in (b"CA", b"CB"):
                    continue
                chain = line[21:22]
                residue = (line[22:26], line[26:27])
                chains.setdefault(chain, {})
                order.setdefault(chain, [])
                if residue not in chains[chain]:
                    chains[chain][residue] = {}
                    order[chain].append(residue)
                chains[chain][residue][atom] = (
                    float(line[30:38]), float(line[38:46]), float(line[46:54])
                )
    except (OSError, ValueError, IndexError):
        return None

    candidates = []
    for chain, residues in order.items():
        coordinates = []
        for residue in residues:
            atoms = chains[chain][residue]
            ca = atoms.get(b"CA")
            if ca is not None:
                coordinates.append(atoms.get(b"CB", ca))
        if len(coordinates) >= 4:
            candidates.append(coordinates)
    if not candidates:
        return None
    return Path(path).stem, torch.tensor(max(candidates, key=len), dtype=torch.float32)


def coordinates_to_contact_map(
    coordinates: torch.Tensor, map_size: int, cutoff_angstrom: float
) -> torch.Tensor:
    distances = torch.cdist(coordinates, coordinates, p=2)
    contact = (distances <= float(cutoff_angstrom)).float()
    contact.fill_diagonal_(0.0)
    contact = F.interpolate(
        contact[None, None], size=(int(map_size), int(map_size)), mode="nearest"
    )
    return clear_diagonal(symmetrize_map(contact)).squeeze(0)


def load_contact_map(path: str | Path, map_size: int, cutoff_angstrom: float):
    parsed = parse_contact_coordinates(path)
    if parsed is None:
        return None
    name, coordinates = parsed
    return name, coordinates_to_contact_map(coordinates, map_size, cutoff_angstrom)
