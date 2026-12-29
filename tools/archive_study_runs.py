"""Move the retired study runs and model bundles to D after verifying every copy."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/model_runs"
BACKUP = ROOT / "data/models_final"
ARCHIVE = Path(r"D:\Studienarbeit\Archiv_BiBaZu_AutoTune")
LIBRARY = Path(os.environ["APPDATA"]) / "BiBaZuAutoTune/ml_models"
TRANSFER = ROOT / "data/.archive_transfer"
PROTECTED_RUNS = ("2026-12-28_Finale_LOWO", "2026-12-29_Experimenteller_Modellvergleich")
RETIRED_RUNS = (
    "2026-12-24",
    "2026-12-26",
    "2026-12-26_Hyperparametervergleich",
    "2026-12-26_Residual_Hyperparameter",
    "2026-12-28_Finale_LOWO",
    "2026-12-28_Finale_LOWO_Diagnose_RF_MLP",
    "2026-12-28_HPO_Empfehlungserfolg",
    "2026-12-28_LOWO_Exploration_Hyperparameter_Features",
    "2026-12-29_Experimenteller_Modellvergleich",
    "2026-12-29_Rastervergleich_HPO",
)


def sha256(path):
    with native(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def native(path):
    # Windows' extended-length spelling supports original nested figure filenames.
    value = str(path.absolute())
    return Path(value if value.startswith("\\\\?\\") else "\\\\?\\" + value)


def scan_tree(root):
    root = native(root)
    files = {}
    directories = set()
    pending = [root]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                path = Path(entry.path)
                relative = path.relative_to(root)
                if entry.is_symlink():
                    raise ValueError(f"Unexpected link in archive source: {path}")
                if entry.is_dir(follow_symlinks=False):
                    if entry.is_junction():
                        raise ValueError(f"Unexpected junction in archive source: {path}")
                    directories.add(relative)
                    pending.append(path)
                else:
                    files[relative] = entry.stat(follow_symlinks=False).st_size
    return directories, files


def inventory(root):
    root = native(root)
    directories, sizes = scan_tree(root)
    paths = list(sizes)
    # Concurrent reads are especially helpful for the many small HPO files.
    with ThreadPoolExecutor(max_workers=12 if len(paths) > 500 else 3) as pool:
        hashes = pool.map(sha256, (root / relative for relative in paths))
        files = {
            relative: (sizes[relative], checksum)
            for relative, checksum in zip(paths, hashes, strict=True)
        }
    return directories, files


def checked_path(parent, name):
    parent = parent.resolve(strict=True)
    path = parent / name
    if path.is_symlink() or path.is_junction() or path.resolve().parent != parent:
        raise ValueError(f"Unexpected archive path: {path}")
    return path


def tree_digest(files):
    digest = hashlib.sha256()
    for relative, (size, checksum) in sorted(files.items()):
        digest.update(f"{relative.as_posix()}\0{size}\0{checksum}\n".encode())
    return digest.hexdigest()


def remove_verified_source(source, destination):
    if source.resolve().parent not in {RUNS.resolve(), LIBRARY.resolve()}:
        raise ValueError(f"Source outside authorized roots: {source}")
    if not destination.resolve().is_relative_to(ARCHIVE.resolve()):
        raise ValueError(f"Archive outside target directory: {destination}")
    shutil.rmtree(native(source))


def staged_inventory(source):
    path = TRANSFER / f"{source.name}.json"
    if not path.is_file() or source.parent != RUNS.resolve():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {Path(d) for d in data["directories"]}, {
        Path(p): (size, checksum) for p, size, checksum in data["files"]
    }


def move_verified(source, destination, manifest):
    if not source.exists():
        if destination.exists() and str(source) in manifest:
            print(f"Already archived {source.name}", flush=True)
            return
        raise FileNotFoundError(source)
    assert source.is_dir() and not source.is_symlink() and not source.is_junction()
    staged = staged_inventory(source)
    if staged is None:
        initial = scan_tree(source)
        print(f"Copying {source.name}: {len(initial[1])} files", flush=True)
        # Robocopy understands Windows long paths and efficiently copies many small files.
        # It never removes the source or any destination files in this invocation.
        result = subprocess.run(
            [
                "robocopy",
                str(source),
                str(destination),
                "/E",
                "/COPY:DAT",
                "/DCOPY:DAT",
                "/MT:16",
                "/R:1",
                "/W:1",
                "/XJ",
                "/NFL",
                "/NDL",
                "/NJH",
                "/NJS",
                "/NP",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if result.returncode >= 8:
            raise OSError(f"Robocopy failed ({result.returncode}): {result.stdout} {result.stderr}")
        with ThreadPoolExecutor(max_workers=2) as pool:
            source_future = pool.submit(inventory, source)
            archive_future = pool.submit(inventory, destination)
            directories, files = source_future.result()
            assert archive_future.result() == (directories, files), destination
        assert initial == (directories, {p: size for p, (size, _) in files.items()}), source
    else:
        directories, files = staged
        destination.mkdir(exist_ok=True)
        for directory in sorted(directories):
            native(destination / directory).mkdir(parents=True, exist_ok=True)
        for relative, (size, checksum) in files.items():
            target = native(destination / relative)
            if target.exists():
                if target.stat().st_size != size or sha256(target) != checksum:
                    raise ValueError(f"Conflicting archive file: {target}")
            else:
                temp = target.with_name(target.name + ".archive-partial")
                transfer_file = TRANSFER / source.name / relative
                original = transfer_file if transfer_file.is_file() else source / relative
                shutil.copy2(native(original), temp)
                if temp.stat().st_size != size or sha256(temp) != checksum:
                    raise IOError(f"Archive verification failed: {temp}")
                temp.replace(target)
        assert inventory(destination) == (directories, files), destination
    manifest[str(source)] = {
        "original": str(source),
        "archive": str(destination),
        "files": len(files),
        "bytes": sum(size for size, _ in files.values()),
        "tree_sha256": tree_digest(files),
    }
    save_manifest(manifest)
    # A protected original can only be removed by the workspace account that owns it.
    if staged is None:
        remove_verified_source(source, destination)
    state = "Archived" if staged is None else "Verified copy; workspace cleanup pending"
    print(
        f"{state} {source.name}: {len(files)} files, "
        f"{sum(size for size, _ in files.values()) / 2**30:.3f} GiB",
        flush=True,
    )


def save_manifest(manifest):
    path = ARCHIVE / "Inventar.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=("original", "archive", "files", "bytes", "tree_sha256"), delimiter=";"
        )
        writer.writeheader()
        writer.writerows(manifest.values())
    temp.replace(path)


def stage_protected():
    """Copy the original owner-only bundles into a workspace-inherited directory."""
    TRANSFER.mkdir(exist_ok=True)
    for name in PROTECTED_RUNS:
        source = checked_path(RUNS, name)
        if not source.exists():
            continue
        directories, files = inventory(source)
        if name == PROTECTED_RUNS[0]:
            bundles = {p.parent for p in files if p.name == "model.skops"}
        else:
            bundles = {
                p.parent
                for p in files
                if p.name == "model.skops"
                and (source / p.parent / "metadata.json").is_file()
                and "balanced" in (source / p.parent / "metadata.json").read_text(encoding="utf-8")
            }
        for relative, (size, checksum) in files.items():
            if not any(relative.is_relative_to(bundle) for bundle in bundles):
                continue
            target = TRANSFER / name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or sha256(target) != checksum:
                shutil.copy2(native(source / relative), native(target))
            assert target.stat().st_size == size and sha256(target) == checksum
        (TRANSFER / f"{name}.json").write_text(
            json.dumps(
                {
                    "directories": [p.as_posix() for p in sorted(directories)],
                    "files": [
                        [p.as_posix(), size, checksum] for p, (size, checksum) in files.items()
                    ],
                }
            ),
            encoding="utf-8",
        )
        print(f"Staged protected bundles and inventoried {name}", flush=True)


def finish_protected():
    """Recheck both trees using the original workspace account before cleanup."""
    with (ARCHIVE / "Inventar.csv").open(encoding="utf-8-sig", newline="") as file:
        manifest = {r["original"]: r for r in csv.DictReader(file, delimiter=";")}
    for name in PROTECTED_RUNS:
        source = checked_path(RUNS, name)
        destination = checked_path(ARCHIVE / "model_runs", name)
        if not source.exists() or str(source) not in manifest:
            continue
        with ThreadPoolExecutor(max_workers=2) as pool:
            source_future = pool.submit(inventory, source)
            archive_future = pool.submit(inventory, destination)
            directories, files = source_future.result()
            assert archive_future.result() == (directories, files), destination
        assert tree_digest(files) == manifest[str(source)]["tree_sha256"]
        remove_verified_source(source, destination)
        print(f"Archived {name} via verified workspace cleanup", flush=True)
    # Only transient, verified duplicate copies created by stage_protected are removed.
    if all(not (RUNS / name).exists() for name in PROTECTED_RUNS) and TRANSFER.exists():
        assert TRANSFER.resolve().parent == (ROOT / "data").resolve()
        shutil.rmtree(native(TRANSFER))


def main():
    required = (
        "01_Brier_Optimierung/Nachweis.zip",
        "02_Ausgewogene_Optimierung/Nachweis.zip",
        "03_Rasterbilder_Studienarbeit/README.md",
        "04_LOWO_Vorvalidierung/Nachweis.zip",
        "05_Experimentelle_Validierung/Versuchsplan.csv",
        "README.md",
    )
    assert all((RUNS / path).is_file() for path in required)
    assert len(list((RUNS / "03_Rasterbilder_Studienarbeit").rglob("*.png"))) == 2064
    with (BACKUP / "Modelle.csv").open(encoding="utf-8-sig", newline="") as file:
        keep = {r["model_id"] for r in csv.DictReader(file, delimiter=";")}
    assert len(keep) == 19
    for name in keep:
        backup = checked_path(BACKUP, name)
        installed = checked_path(LIBRARY, name)
        for filename in ("model.skops", "training_snapshot.npz"):
            assert sha256(backup / filename) == sha256(installed / filename), name
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    runs_archive = ARCHIVE / "model_runs"
    models_archive = ARCHIVE / "alte_modelle"
    runs_archive.mkdir(exist_ok=True)
    models_archive.mkdir(exist_ok=True)
    manifest_path = ARCHIVE / "Inventar.csv"
    manifest = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as file:
            manifest = {r["original"]: r for r in csv.DictReader(file, delimiter=";")}
    for name in RETIRED_RUNS:
        move_verified(checked_path(RUNS, name), checked_path(runs_archive, name), manifest)
    for folder in sorted(LIBRARY.iterdir()):
        if folder.is_dir() and folder.name not in keep:
            # Model IDs are 32 hexadecimal characters; leave other user folders in place.
            if len(folder.name) != 32 or any(c not in "0123456789abcdef" for c in folder.name):
                print(f"Skipped non-model folder: {folder.name}", flush=True)
                continue
            assert (folder / "metadata.json").is_file() and (folder / "model.skops").is_file(), (
                folder
            )
            move_verified(
                checked_path(LIBRARY, folder.name),
                checked_path(models_archive, folder.name),
                manifest,
            )
    assert {
        p.name for p in LIBRARY.iterdir() if p.is_dir() and (p / "metadata.json").is_file()
    } == keep
    print(f"Archive verified: {len(manifest)} directories, 19 active models", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("stage", "copy", "finish"), default="copy")
    args = parser.parse_args()
    if args.stage == "stage":
        stage_protected()
    elif args.stage == "finish":
        finish_protected()
    else:
        main()
