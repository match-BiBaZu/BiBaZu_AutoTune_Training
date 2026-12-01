"""Measure catalogue features against their nominal CAD bodies using Open CASCADE."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader

BASE_SECTIONS = {"D": "triangle", "K": "circle", "Q": "square", "R": "rectangle"}
BASE_HEIGHTS = {"f": 10.0, "k": 30.0, "l": 80.0}


def reference_body(name):
    section, size = name[:2]
    height = BASE_HEIGHTS[size]
    width = 80.0 if size == "f" else 20.0
    origin = (0.0, 0.0, 0.0)
    if section == "D":
        depth = width * math.sqrt(3) / 2
        outline = BRepBuilderAPI_MakePolygon(
            gp_Pnt(0, 0, 0), gp_Pnt(width, 0, 0), gp_Pnt(width / 2, depth, 0), True
        ).Wire()
        face = BRepBuilderAPI_MakeFace(outline).Face()
        return (width, depth, height), BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape()
    if section == "K":
        radius = width / 2
        center = 12.0 if name == "Kk1a" else radius
        axis = gp_Ax2(gp_Pnt(center, center, 0), gp_Dir(0, 0, 1))
        return (width, width, height), BRepPrimAPI_MakeCylinder(axis, radius, height).Shape()
    if name == "Rf3a":
        # This catalogue plate lies in XZ, with its 10 mm thickness along Y.
        shape = BRepPrimAPI_MakeBox(gp_Pnt(0, 10, 0), 80, 10, 60).Shape()
        return (60.0, 80.0, height), shape
    depth = width
    if section == "R":
        width = 60.0 if size == "f" else 15.0
    if name == "Rl1a":
        origin = (7.5, 5.0, 5.0)
    elif name == "Rk1a":
        origin = (3.0, 0.0, 0.0)
    elif name == "Qk1a":
        origin = (3.0, 3.0, 0.0)
    shape = BRepPrimAPI_MakeBox(gp_Pnt(*origin), width, depth, height).Shape()
    return (width, depth, height), shape


def volume(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, 1e-9, True)
    return props.Mass()


def bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return box.Get()


def difference_volume(left, right):
    difference = BRepAlgoAPI_Cut(left, right)
    if not difference.IsDone():
        raise ValueError("CAD-Volumendifferenz konnte nicht berechnet werden.")
    return max(0.0, volume(difference.Shape()))


def describe(part, step, mesh):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"STEP konnte nicht gelesen werden: {step}")
    workpiece = reader.OneShape()
    dimensions, base = reference_body(part)
    base_volume = volume(base)
    workpiece_volume = volume(workpiece)
    missing_volume = difference_volume(base, workpiece)
    outside_volume = difference_volume(workpiece, base)
    if not math.isclose(
        base_volume - missing_volume + outside_volume, workpiece_volume, abs_tol=0.01
    ):
        raise ValueError(f"Ungültige Volumenbilanz: {part}")
    position = {"i": "internal", "a": "external"}[part[-1]]
    if (missing_volume if position == "internal" else outside_volume) < 1:
        raise ValueError(f"CAD-Vergleich bestätigt die Katalogkennung nicht: {part}")
    part_bounds, base_bounds = bounds(workpiece), bounds(base)
    overhang = max(
        0.0,
        *(base_bounds[i] - part_bounds[i] for i in range(3)),
        *(part_bounds[i] - base_bounds[i] for i in range(3, 6)),
    )
    return {
        "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
        "id": part,
        "base_section": BASE_SECTIONS[part[0]],
        "feature_position": position,
        "base_width_mm": round(dimensions[0], 4),
        "base_depth_mm": round(dimensions[1], 4),
        "base_height_mm": round(dimensions[2], 4),
        "base_volume_mm3": round(base_volume, 3),
        "removed_volume_mm3": round(missing_volume, 3),
        "added_volume_mm3": round(outside_volume, 3),
        "removed_volume_fraction": round(missing_volume / base_volume, 6),
        "added_volume_fraction": round(outside_volume / base_volume, 6),
        "max_axial_overhang_mm": round(overhang, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="directory containing paired STL and STEP files")
    args = parser.parse_args()
    meshes = {p.stem: p for p in args.catalog.iterdir() if p.suffix.lower() == ".stl"}
    steps = {p.stem: p for p in args.catalog.iterdir() if p.suffix.lower() == ".step"}
    if not meshes or meshes.keys() != steps.keys():
        parser.error("The catalogue must contain matching STL and STEP files.")
    rows = [describe(part, steps[part], meshes[part]) for part in sorted(meshes)]
    if len({row["mesh_sha256"] for row in rows}) != len(rows):
        parser.error("The catalogue contains identical STL files under different names.")
    output = (
        Path(__file__).resolve().parents[1] / "src/bibazu_autotune_training/workpiece_catalog.csv"
    )
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} catalogue references written to {output}")


if __name__ == "__main__":
    main()
