"""Look up nominal workpiece features for a known catalogue STL."""

import csv
from functools import cache
from pathlib import Path


@cache
def _catalog():
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        fields = tuple(field for field in rows.fieldnames if field != "mesh_sha256")
        parts = {
            row["mesh_sha256"]: {
                field: float(row[field])
                if field.endswith(("_mm", "_mm3", "_fraction"))
                else row[field]
                for field in fields
            }
            for row in rows
        }
    return fields, parts


def catalog_features(snapshot):
    fields, parts = _catalog()
    mesh_hash = snapshot.get("mesh_sha256")
    if snapshot.get("import_unit", "mm") == "mm" and isinstance(mesh_hash, str):
        if part := parts.get(mesh_hash):
            return part.copy()
    return dict.fromkeys(fields)
