from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pymatgen.core import Element, Structure

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):  # type: ignore[override]
        return iterable if iterable is not None else []


INPUT_CSV = Path("mp_20/train.csv")
OUTPUT_JSONL = Path("cache/mp/mp_structures/processed_structures.jsonl")
VOCAB_PATH = Path("cache/mp/mp_structures/species_vocab.json")


def detect_cif_column(frame: pd.DataFrame) -> str:
    print("Columns:", list(frame.columns))
    for candidate in ("cif", "structure"):
        if candidate in frame.columns:
            return candidate
    raise KeyError("Could not find a CIF column. Expected one of: 'cif', 'structure'.")


def main() -> None:
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    cif_column = detect_cif_column(df)

    parsed_rows: list[tuple[str, Structure]] = []
    species_set: set[str] = set()
    skipped = 0

    iterator = tqdm(df.iterrows(), total=len(df), desc="Parsing MP-20 CSV", unit="row")
    for index, row in iterator:
        try:
            cif_str = row[cif_column]
            structure = Structure.from_str(cif_str, fmt="cif")
            material_id = str(row.get("material_id", f"mp20-{index}"))

            parsed_rows.append((material_id, structure))
            for site in structure:
                species_set.add(site.specie.symbol)
        except Exception:
            skipped += 1

    sorted_species = sorted(species_set, key=lambda symbol: Element(symbol).Z)
    species_vocab = {symbol: idx for idx, symbol in enumerate(sorted_species)}

    with OUTPUT_JSONL.open("w", encoding="utf-8") as jsonl_handle:
        for material_id, structure in tqdm(parsed_rows, desc="Writing JSONL", unit="structure"):
            lattice = structure.lattice
            species_symbols = [site.specie.symbol for site in structure.sites]
            atomic_numbers = [int(site.specie.Z) for site in structure.sites]
            species_ids = [species_vocab[symbol] for symbol in species_symbols]

            record = {
                "material_id": material_id,
                "num_atoms": int(len(structure)),
                "num_elements": int(len(set(species_symbols))),
                "lattice": {
                    "a": float(lattice.a),
                    "b": float(lattice.b),
                    "c": float(lattice.c),
                    "alpha": float(lattice.alpha),
                    "beta": float(lattice.beta),
                    "gamma": float(lattice.gamma),
                },
                "species": species_symbols,
                "species_ids": species_ids,
                "atomic_numbers": atomic_numbers,
                "frac_coords": structure.frac_coords.tolist(),
                "formula": structure.composition.reduced_formula,
            }
            jsonl_handle.write(json.dumps(record) + "\n")

    VOCAB_PATH.write_text(json.dumps(species_vocab, indent=2), encoding="utf-8")

    print(f"Processed structures: {len(parsed_rows)}")
    print(f"Skipped rows: {skipped}")
    print(f"JSONL written to: {OUTPUT_JSONL}")
    print(f"Species vocab written to: {VOCAB_PATH}")


if __name__ == "__main__":
    main()
