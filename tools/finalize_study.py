"""Consolidate the frozen December study without fitting any new models."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/model_runs"
ARCHIVE = Path(r"D:\Studienarbeit\Archiv_BiBaZu_AutoTune\model_runs")
MODELS = ROOT / "data/models_final"
OUT = [
    RUNS / name
    for name in (
        "01_Brier_Optimierung",
        "02_Ausgewogene_Optimierung",
        "03_Rasterbilder_Studienarbeit",
        "04_LOWO_Vorvalidierung",
        "05_Experimentelle_Validierung",
    )
]


def source(name):
    local = RUNS / name
    return local if local.is_dir() else ARCHIVE / name


BRIER = source("2026-12-26_Hyperparametervergleich")
HPO = source("2026-12-28_HPO_Empfehlungserfolg")
BASE = source("2026-12-28_Finale_LOWO")
COMPARISON = source("2026-12-29_Experimenteller_Modellvergleich")
RENDERER = source("2026-12-24")

EXPERIMENT = {
    "Pure_ML_RFC/balanced",
    "Full_PI_RFC/balanced",
    "Residual_PI_RFR/balanced",
    "Residual_PI_MLPR/brier",
    "Residual_PI_GPR/brier",
    "Residual_PI_RFR/brier",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, delimiter=";"):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def write(path, rows):
    assert rows, path
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def markdown(path, content):
    path.write_text(content.strip() + "\n", encoding="utf-8")


def key(row):
    return f"{row['model']}/{row['profile']}"


def final_keys(catalog):
    return {
        k
        for k in catalog
        if k.endswith("/balanced")
        or "_GP" in k
        or k in {"Residual_PI_MLPR/brier", "Residual_PI_RFR/brier"}
    }


def display(record):
    if "_GP" in record["model"] or record["model"] == "Residual_PI_MLPR":
        return record["name"].split(" · ")[0] + " · Unverändert"
    return record["name"]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pack(path, files):
    """Store original relative paths and verify ZIP CRCs before publishing."""
    temporary = path.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for file in sorted(set(files)):
            if file.is_file():
                # The original run directory is meaningful after it is archived.
                run = next(parent for parent in file.parents if parent.name.startswith("2026-12-"))
                archive.write(file, str(Path(run.name) / file.relative_to(run)))
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None, path
    temporary.replace(path)


def evidence_files(folder):
    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix
        in {
            ".csv",
            ".json",
            ".npz",
            ".md",
            ".py",
            ".patch",
            ".pkl",
        }
        and "__pycache__" not in p.parts
    ]


def fold_dir(record, seed, fold):
    model = record["model"]
    if "_GP" in model:
        return BASE / "fits/lowo" / model / f"seed-{seed}-fold-{fold:02}"
    return HPO / "fits/lowo" / record["configuration"] / model / f"s{seed}-f{fold:02}"


def load_trials():
    with np.load(BASE / "data/trials.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def prepare_hpo():
    first, second = OUT[:2]
    weight = BRIER / "weight_comparison"
    chosen = table(weight / "Finale_Empfehlung_Physikgewicht1.csv")
    assert len(chosen) == 12
    write(first / "Hyperparameter_und_Ergebnisse.csv", chosen)
    shutil.copy2(weight / "tested_configurations.csv", first / "Untersuchte_Konfigurationen.csv")
    pack(first / "Nachweis.zip", evidence_files(BRIER))
    markdown(
        first / "README.md",
        """
# Brier-Optimierung (CV5)

7.848 gültige Einzelversuche, 37 Kampagnen, zehn Werkstücke. Fünf werkstückbasierte Falten,
RF/MLP mit Seeds 0, 1, 2. Die finale Auswahl bei vollständigem physikalischem Prior
(a=2, b=2000 mbar, c=1, epsilon=0,02) stammt aus dem ursprünglichen Brier-Vergleich
(261 Modellvalidierungen).

- [Hyperparameter und Ergebnisse](Hyperparameter_und_Ergebnisse.csv) der zwölf Referenzmodelle.
- [Untersuchte Konfigurationen](Untersuchte_Konfigurationen.csv).
- Nachweis.zip enthält die dokumentierten Auswahlstufen, Falten, Ergebnisse und Quellen.

Die ursprünglichen vollständigen Läufe befinden sich im Archiv auf D.
""",
    )
    brier_summary = [
        "",
        "## Finale Brier-Referenzmodelle",
        "",
        "| Ansatz | Modell | Flip-Brier | Log Loss | Accuracy |",
        "|---|---|---:|---:|---:|",
    ]
    for row in chosen:
        brier_summary.append(
            f"| {row['variant']} | {row['family']} | "
            f"{float(row['recommended_brier_flipped']):.5f} | "
            f"{float(row['recommended_log_loss']):.4f} | {float(row['recommended_accuracy']):.2%} |"
        )
    with (first / "README.md").open("a", encoding="utf-8") as file:
        file.write("\n".join(brier_summary) + "\n")
    chosen = table(HPO / "summary/selected_hyperparameters.csv")
    comparison = []
    for family in ("RFC", "MLPC", "RFR", "MLPR"):
        baseline = next(r for r in chosen if r["family"] == family and r["role"] == "current")
        balanced = next(r for r in chosen if r["family"] == family and r["role"] == "balanced")
        delta = float(balanced["brier_flipped"]) - float(baseline["brier_flipped"])
        assert delta <= 0.005 + 1e-12 and baseline["seeds"] == balanced["seeds"] == "3"
        comparison.append(
            {
                "family": family,
                "brier_id": baseline["id"],
                "balanced_id": balanced["id"],
                "brier_parameters": baseline["params"],
                "balanced_parameters": balanced["params"],
                "brier_reference": baseline["brier_flipped"],
                "brier_balanced": balanced["brier_flipped"],
                "delta_brier": delta,
                "top1_reference": baseline["workpiece_top1_success"],
                "top1_balanced": balanced["workpiece_top1_success"],
                "delta_top1": float(balanced["workpiece_top1_success"])
                - float(baseline["workpiece_top1_success"]),
                "seeds": 3,
            }
        )
    write(second / "Vergleich_Brier_Ausgewogen.csv", comparison)
    shutil.copy2(HPO / "summary/cv5_seed0.csv", second / "Kandidaten_Seed0.csv")
    shutil.copy2(HPO / "summary/cv5_seed_means.csv", second / "Bestaetigte_Kandidaten.csv")
    files = [p for p in HPO.iterdir() if p.suffix in {".json", ".csv", ".py", ".md"}]
    files += evidence_files(HPO / "summary") + evidence_files(HPO / "results/cv5")
    for configuration in {row[role] for row in comparison for role in ("brier_id", "balanced_id")}:
        files += evidence_files(HPO / "fits/cv5" / configuration)
    pack(second / "Nachweis.zip", files)
    markdown(
        second / "README.md",
        """
# Ausgewogene Optimierung (CV5)

Die Auswahl wurde vor LOWO festgelegt. Aus den zuvor bestätigten Kandidaten wird die
werkstücksgemittelte Top-1-Erfolgsquote maximiert, unter der Nebenbedingung
Flip-Brier ≤ Brier-Referenz + 0,005. Die finale Auswahl verwendet die drei Seeds 0, 1, 2.
Die GP-Einstellungen und das Residual-MLP bleiben erhalten.

- [Brier-Referenz und ausgewogene Konfiguration](Vergleich_Brier_Ausgewogen.csv) mit Differenzen.
- [Explorative Kandidaten (Seed 0)](Kandidaten_Seed0.csv).
- [Bestätigte Kandidaten](Bestaetigte_Kandidaten.csv).
- Nachweis.zip enthält Auswahlkriterien, CV5-Auswertungen, Faltennachweise und Quellcode.

Die Nebenbedingung gilt für die CV5-Auswahl anhand der Modellfamilienmittelwerte.
Die unabhängige LOWO-Vorvalidierung hat einen eigenen Ergebnisordner.
""",
    )
    balanced_summary = [
        "",
        "## Vergleich der finalen Einstellungen",
        "",
        "| Modell | Brier-Referenz | Brier ausgewogen | Top 1 Referenz | Top 1 ausgewogen |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in comparison:
        balanced_summary.append(
            f"| {row['family']} | {float(row['brier_reference']):.5f} | "
            f"{float(row['brier_balanced']):.5f} | {float(row['top1_reference']):.2%} | "
            f"{float(row['top1_balanced']):.2%} |"
        )
    with (second / "README.md").open("a", encoding="utf-8") as file:
        file.write("\n".join(balanced_summary) + "\n")


def prepare_lowo(catalog, keys, trials):
    output = OUT[3]
    rows = [r for r in table(COMPARISON / "LOWO_Gesamtvergleich.csv") if key(r) in keys]
    assert len(rows) == 13
    recommendations = []
    files = evidence_files(BASE / "data") + evidence_files(BASE / "source")
    files += [
        BASE / name
        for name in ("METHOD.md", "environment.json", "AutoTune.patch", "Training.patch")
    ]
    from bibazu_autotune_training.prevalidation_metrics import metrics as prediction_metrics

    for row in rows:
        record = catalog[key(row)]
        seed_metrics = []
        for seed in range(int(row["seeds"])):
            probabilities = np.empty((len(trials["labels"]), 3))
            seen = np.zeros(len(probabilities), dtype=int)
            by_part = defaultdict(list)
            for fold in range(10):
                folder = fold_dir(record, seed, fold)
                fit = read(folder / "result.json")
                assert fit["model"] == row["model"] and fit["seed"] == seed and fit["fold"] == fold
                assert fit.get("group_config", record["configuration"]) == record["configuration"]
                if fit.get("reused") == "existing_identical_lowo":
                    relative = Path(fit["reuse_source"]).relative_to(RUNS)
                    original = source(relative.parts[0]).joinpath(*relative.parts[1:])
                    with (
                        np.load(folder / "oof.npz", allow_pickle=False) as reused,
                        np.load(original / "oof.npz", allow_pickle=False) as original_data,
                    ):
                        assert all(
                            np.array_equal(reused[k], original_data[k]) for k in original_data.files
                        )
                with np.load(folder / "oof.npz", allow_pickle=False) as data:
                    idx = data["indices"]
                    assert np.array_equal(np.sort(idx), np.flatnonzero(trials["folds"] == fold))
                    probabilities[idx] = data["probabilities"]
                    seen[idx] += 1
                for rec in read(folder / "recommendations.json"):
                    if rec["rank"] != 1:
                        continue
                    assert rec["trials"] > 0
                    by_part[rec["part"]].append(rec)
                    recommendations.append(
                        {"model": row["model"], "profile": row["profile"], "seed": seed, **rec}
                    )
                files += evidence_files(folder)
            assert np.all(seen == 1) and len(by_part) == 10
            assert sum(map(len, by_part.values())) == 36
            metrics = prediction_metrics(
                trials["labels"], probabilities, np.zeros(len(probabilities))
            )
            seed_metrics.append(
                {
                    "brier": metrics["brier_flipped"],
                    "accuracy": metrics["accuracy"],
                    "log_loss": metrics["log_loss"],
                    "top1_workpiece": mean(
                        mean(r["success_rate"] for r in group) for group in by_part.values()
                    ),
                    "regret_workpiece": mean(
                        mean(r["regret"] for r in group) for group in by_part.values()
                    ),
                }
            )
        for metric in seed_metrics[0]:
            computed = mean(m[metric] for m in seed_metrics)
            assert np.isclose(computed, float(row[metric]), atol=1e-10), (
                key(row),
                metric,
                computed,
                row[metric],
            )
    columns = (
        "model",
        "profile",
        "configuration",
        "seeds",
        "brier",
        "log_loss",
        "accuracy",
        "top1_workpiece",
        "regret_workpiece",
    )
    summary = [{**{k: row[k] for k in columns}, "name": display(catalog[key(row)])} for row in rows]
    write(output / "LOWO_Ergebnisse.csv", summary)
    write(
        output / "LOWO_Werkstuecke.csv",
        [r for r in table(COMPARISON / "LOWO_Werkstuecke_Gesamtvergleich.csv") if key(r) in keys],
    )
    write(output / "LOWO_Top1_Empfehlungen.csv", recommendations)
    pack(output / "Nachweis.zip", files)
    lines = [
        "# Finale LOWO-Vorvalidierung",
        "",
        "13 Modelle · 10 Werkstücke · 36 Aufgaben · 7.848 Einzelversuche.",
        "",
        "RF/MLP: drei Seeds. GPs: Seed 0. Brier, Log Loss und Accuracy werden pro Seed",
        "über alle Einzelversuche ausgewertet. Top 1 und Regret sind ungewichtete "
        "Werkstückmittelwerte.",
        "Die Empfehlungen verwenden ausschließlich tatsächlich gemessene Einstellungen. "
        "Alle Metriken wurden aus den OOF-Vorhersagen und Empfehlungen geprüft.",
        "",
        "| Modell | Flip-Brier | Log Loss | Accuracy | Top 1 | Regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda row: float(row["brier"])):
        lines.append(
            f"| {row['name']} | {float(row['brier']):.5f} | {float(row['log_loss']):.4f} | "
            f"{float(row['accuracy']):.2%} | {float(row['top1_workpiece']):.2%} | "
            f"{float(row['regret_workpiece']):.2%} |"
        )
    lines += [
        "",
        "[Ergebnistabelle](LOWO_Ergebnisse.csv) · [Werkstücke](LOWO_Werkstuecke.csv) · "
        "[Top-1-Empfehlungen je Seed](LOWO_Top1_Empfehlungen.csv)",
        "",
        "Nachweis.zip enthält die Datengrundlage, Falten, OOF-Vorhersagen, Raster, "
        "Empfehlungen und den eingefrorenen Quellcode. Die ursprünglichen Modellfits liegen auf D.",
    ]
    markdown(output / "README.md", "\n".join(lines))


def prepare_experiment(catalog, cases):
    output = OUT[4]
    case_map = {c["key"]: c for c in cases if c["type"] == "validation"}
    assert len(case_map) == 10 and len({c["name"] for c in case_map.values()}) == 8
    rows = [
        r
        for r in table(COMPARISON / "Top1_Parameterempfehlungen.csv")
        if r["case"] in case_map and key(r) in EXPERIMENT
    ]
    assert len(rows) == 60 and len({(r["case"], key(r)) for r in rows}) == 60
    groups = defaultdict(list)
    for row in rows:
        assert not row["observed_success"]
        case = case_map[row["case"]]
        row.update(
            model_name=display(catalog[key(row)]),
            offset_mm=case["offset_mm"],
            array=4,
            nozzle=1,
            conveyor_speed_mm_s=100,
            delay_ms=0,
            edge_id=case["edge_id"],
            mesh_sha256=case["mesh_sha256"],
        )
        groups[(row["case"], int(row["pressure_mbar"]), int(row["pulse_ms"]))].append(row)
    write(output / "Parameterempfehlungen_6_Modelle.csv", rows)
    plan = []
    for (case_key, pressure, pulse), group in sorted(groups.items()):
        case = case_map[case_key]
        plan.append(
            {
                "case": case_key,
                "part": case["name"],
                "task": case["title"],
                "edge_id": case["edge_id"],
                "mesh_sha256": case["mesh_sha256"],
                "array": 4,
                "nozzle": 1,
                "conveyor_speed_mm_s": 100,
                "delay_ms": 0,
                "offset_mm": case["offset_mm"],
                "pressure_mbar": pressure,
                "pulse_ms": pulse,
                "models": " | ".join(r["model_name"] for r in group),
                "target_valid_trials": 50,
                "target_success_fraction": 0.9,
                "valid_trials": "",
                "successful_trials": "",
                "observed_success": "",
            }
        )
    assert len(plan) == 53
    plan_path = output / "Versuchsplan.csv"
    if not plan_path.exists():
        write(plan_path, plan)
    else:
        existing = table(plan_path)
        if "conveyor_speed_mm_s" not in existing[0]:
            for row in existing:
                row.update(conveyor_speed_mm_s=100, delay_ms=0)
            write(plan_path, existing)
    markdown(
        output / "README.md",
        f"""
# Experimentelle Validierung

Sechs Modellkonfigurationen, zehn Y-Reorientierungsaufgaben an acht unbekannten Werkstücken.
60 modellbezogene Empfehlungen ergeben {len(plan)} unterschiedliche Parameterkombinationen
je Aufgabe. Je Kombination sind 50 gültige Versuche vorgesehen, insgesamt {len(plan) * 50}.
Der Zielwert ist 90 % erfolgreiche Reorientierungen (mindestens 45 von 50).

- [Parameterempfehlungen aller sechs Modelle](Parameterempfehlungen_6_Modelle.csv).
- [Versuchsplan mit zusammengefassten identischen Empfehlungen](Versuchsplan.csv).
- [Rasterbilder](../03_Rasterbilder_Studienarbeit/Validierungswerkstuecke).

Die Erfolgsquoten bleiben bis zur physischen Versuchsdurchführung offen.
""",
    )


def prepare_models(catalog):
    MODELS.mkdir(exist_ok=True)
    for record in catalog.values():
        source_bundle = COMPARISON / record["bundle"]
        destination = MODELS / source_bundle.name
        destination.mkdir(exist_ok=True)
        for file in source_bundle.iterdir():
            target = destination / file.name
            checksum = sha256(file)
            if not target.is_file() or sha256(target) != checksum:
                shutil.copy2(file, target)
            assert sha256(target) == checksum, target
        metadata = read(destination / "metadata.json")
        assert metadata["trials"] == 7848 and metadata["model_id"] == destination.name
        report = read(destination / "lowo_validation.json")
        assert report["status"] == "validated"
        provenance = report.get("precomputed_provenance", {})
        if provenance:
            assert provenance["model_sha256"] == sha256(destination / "model.skops")
            assert provenance["snapshot_sha256"] == sha256(destination / "training_snapshot.npz")
    write(
        MODELS / "Modelle.csv",
        [
            {
                "model": r["model"],
                "profile": r["profile"],
                "name": display(r),
                "model_id": Path(r["bundle"]).name,
                "configuration": r["configuration"],
                "installed": r["installed"],
                "archive_source": str(ARCHIVE / COMPARISON.name / r["bundle"]),
            }
            for r in catalog.values()
        ],
    )


def prepare():
    for folder in OUT:
        folder.mkdir(exist_ok=True)
    catalog = read(COMPARISON / "models.json")
    keys = final_keys(catalog)
    assert len(catalog) == 19 and len(keys) == 13 and EXPERIMENT <= keys
    cases = read(COMPARISON / "cases.json")
    prepare_hpo()
    print("CV5 complete", flush=True)
    prepare_lowo(catalog, keys, load_trials())
    print("LOWO complete", flush=True)
    prepare_experiment(catalog, cases)
    print("Experiment plan complete", flush=True)
    prepare_models(catalog)
    print("19 model bundles verified", flush=True)
    markdown(
        RUNS / "README.md",
        """
# Finale Studienarbeit

1. [Brier-Optimierung](01_Brier_Optimierung/README.md)
2. [Ausgewogene Optimierung](02_Ausgewogene_Optimierung/README.md)
3. [Rasterbilder für die Studienarbeit](03_Rasterbilder_Studienarbeit/README.md)
4. [LOWO-Vorvalidierung](04_LOWO_Vorvalidierung/README.md)
5. [Experimentelle Validierung](05_Experimentelle_Validierung/README.md)

Die 19 Modellartefakte sind unter [models_final](../models_final/Modelle.csv) dokumentiert.
Die ursprünglichen Läufe und älteren Modelle werden unter
`D:\\Studienarbeit\\Archiv_BiBaZu_AutoTune` archiviert.
""",
    )


def init_renderer():
    global renderer, app, catalog, trials, feature_columns, LowoPlotGrid
    sys.path.insert(0, str(RENDERER))
    import export_thesis_rasters as renderer
    from bibazu_autotune.ml.features import feature_list

    app = renderer.QApplication([])
    renderer.QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts/arial.ttf"))

    class LowoPlotGrid(renderer.PlotGrid):
        def cell(self, pressure, duration):
            if pressure in self.pressure_index and duration in self.duration_index:
                return super().cell(pressure, duration)
            # The restricted recommendation can lie between fine-grid cells (e.g. 5750/75).
            # Keep its precise coordinates without snapping it to a different setting.
            width = self.area.width() / len(self.pressures)
            height = self.area.height() / len(self.durations)
            return renderer.QRectF(
                self.x(pressure) - width / 2, self.y(duration) - height / 2, width, height
            )

    catalog = read(COMPARISON / "models.json")
    trials = load_trials()
    source_names = [name for name, _ in feature_list("residual-fill-2x2x2-axis-v4")]
    feature_columns = {}
    for k, record in catalog.items():
        metadata = read(COMPARISON / record["bundle"] / "metadata.json")
        feature_columns[k] = [
            source_names.index(name) for name, _ in feature_list(metadata["feature_version"])
        ]


def saved(stem):
    path = stem.with_suffix(".png")
    if not path.is_file():
        return False
    reader = renderer.QImageReader(str(path))
    return reader.canRead() and reader.size().width() == 4252 and reader.size().height() == 2126


def plot(
    stem,
    grid,
    values,
    refs,
    quantity,
    best=None,
    count_flags=None,
    *,
    restricted=False,
    refresh=False,
):
    if not refresh and saved(stem):
        return
    temporary = stem.with_name(stem.name + "_partial")
    original_legend = renderer.top_legend

    def restricted_legend(painter, entries, area=renderer.PLOT):
        original_legend(
            painter,
            [
                (kind, label.replace("Recommended setting:", "Restricted setting:"), color)
                for kind, label, color in entries
            ],
            area,
        )

    if restricted:
        renderer.top_legend = restricted_legend
    try:
        renderer.save_figure(
            temporary, grid, values, refs, quantity, best=best, count_flags=count_flags
        )
        assert saved(temporary), temporary
        temporary.with_suffix(".png").replace(stem.with_suffix(".png"))
    finally:
        renderer.top_legend = original_legend


def grid_points(pressures, durations):
    return [(int(p), int(d)) for d in durations for p in pressures]


def model_plots(folder, data, setup, model_key, *, restricted=False, fold=None, refresh=False):
    record = catalog[model_key]
    profile = (
        "unveraendert"
        if "_GP" in model_key or record["model"] == "Residual_PI_MLPR"
        else record["profile"]
    )
    prefix = f"{record['model']}_{profile}"
    pressures = setup["plot_pressures"]
    durations = setup["plot_durations"]
    points = grid_points(pressures, durations)
    grid = (LowoPlotGrid if restricted else renderer.PlotGrid)(pressures, durations, renderer.PLOT)
    probs = data["plot_probabilities"][:, 0]
    if restricted:
        from bibazu_autotune.ml.search import _selection_scores

        # Show all predictions on the dense grid; evaluate the recommendation only
        # against the original measured grid and keep its established coordinates.
        scores = _selection_scores(pressures, durations, probs)
        measured_points = grid_points(setup["pressures"], setup["durations"])
        index = int(data["recommendation_indices"][0])
        assert setup["measured"][index]
        best = measured_points[index]
        assert pressures[0] <= best[0] <= pressures[-1] and durations[0] <= best[1] <= durations[-1]
        # Extrapolation is relative to the workpieces seen by this fold's estimator.
        columns = feature_columns[model_key]
        training = trials["features"][trials["folds"] != fold][:, columns]
        features = setup["plot_features"][:, columns]
        minimum, maximum = training.min(axis=0), training.max(axis=0)
        outside = (
            ((features < minimum) & ~np.isclose(features, minimum, rtol=1e-8, atol=1e-12))
            | ((features > maximum) & ~np.isclose(features, maximum, rtol=1e-8, atol=1e-12))
        ).any(axis=1)
    else:
        scores = data["plot_selection_scores"]
        best = points[int(data["plot_selection_indices"][0])]
        outside = data["plot_outside_features"].any(axis=1)
    assert len(probs) == len(scores) == len(points)
    for name, quantity, values in (("PFlip", "P(Flip)", probs), ("Score", "Score", scores)):
        cells = {
            point: renderer.Cell(renderer.heatmap_color(float(value)), extrapolated=bool(extra))
            for point, value, extra in zip(points, values, outside, strict=True)
        }
        plot(
            folder / f"{prefix}_{name}",
            grid,
            cells,
            setup["plot_reference_sps_mbar"],
            quantity,
            best,
            restricted=restricted,
            refresh=refresh,
        )


def measured_plots(folder, setup):
    grid = renderer.PlotGrid(setup["pressures"], setup["durations"], renderer.PLOT)
    points = grid_points(grid.pressures, grid.durations)
    counts, probs = {}, {}
    tie = missing = False
    for point, (f, n, o), measured in zip(points, setup["counts"], setup["measured"], strict=True):
        triple = (int(n), int(f), int(o))
        if measured:
            maximum = max(triple)
            tied = triple.count(maximum) > 1
            tie |= tied
            color = (
                renderer.TIE
                if tied
                else renderer.QColor(renderer.OUTCOME_COLORS[triple.index(maximum)])
            )
            counts[point] = renderer.Cell(color, "/".join(map(str, triple)))
            probs[point] = renderer.Cell(renderer.heatmap_color(f / sum(triple)))
        else:
            missing = True
            counts[point] = renderer.Cell(renderer.NO_DATA, "–")
            probs[point] = renderer.Cell(renderer.NO_DATA)
    plot(
        folder / "Measured_FlipFraction", grid, probs, [None] * len(grid.durations), "Flip fraction"
    )
    plot(
        folder / "Measured_ClassCounts",
        grid,
        counts,
        setup["reference_sps_mbar"],
        "Counts",
        count_flags=(tie, missing, False, False),
    )


def development_folder_name(case):
    angle = case["title"].split(" | ")[1].replace("°", "deg")
    return f"{angle}_{Path(case['key']).name}"


def development_folder(root, case):
    parent = root / case["name"]
    old = parent / Path(case["key"]).name
    new = parent / development_folder_name(case)
    if old.is_dir() and not new.exists():
        old.rename(new)
    return new


def render_case(case):
    path = COMPARISON / "grids" / case["key"]
    with np.load(path / "setup.npz", allow_pickle=False) as z:
        setup = {key: z[key] for key in z.files}
    folder_name = Path(case["key"]).name
    if case["type"] == "development":
        task = folder_name
        folds = np.unique(trials["folds"][trials["tasks"] == task])
        assert len(folds) == 1
        fold = int(folds[0])
        root = OUT[2] / "Entwicklungswerkstuecke"
        measured_folder = development_folder(root / "Messdaten", case)
        full_folder = development_folder(root / "Volltraining", case)
        lowo_folder = development_folder(root / "LOWO", case)
        measured_plots(measured_folder, setup)
        for model_key in sorted(final_keys(catalog)):
            record = catalog[model_key]
            with np.load(
                path / f"{record['model']}_{record['profile']}.npz", allow_pickle=False
            ) as data:
                model_plots(full_folder, data, setup, model_key)
            with np.load(
                fold_dir(record, 0, fold) / "grids" / f"{task}.npz", allow_pickle=False
            ) as data:
                model_plots(
                    lowo_folder,
                    data,
                    setup,
                    model_key,
                    restricted=True,
                    fold=fold,
                )
        return 54
    for model_key in sorted(EXPERIMENT):
        record = catalog[model_key]
        with np.load(
            path / f"{record['model']}_{record['profile']}.npz", allow_pickle=False
        ) as data:
            model_plots(
                OUT[2] / "Validierungswerkstuecke" / case["name"] / folder_name,
                data,
                setup,
                model_key,
            )
    return 12


def refresh_lowo_case(case):
    task = Path(case["key"]).name
    with np.load(COMPARISON / "grids" / case["key"] / "setup.npz", allow_pickle=False) as z:
        setup = {key: z[key] for key in z.files}
    folds = np.unique(trials["folds"][trials["tasks"] == task])
    assert len(folds) == 1
    fold = int(folds[0])
    folder = development_folder(OUT[2] / "Entwicklungswerkstuecke/LOWO", case)
    for model_key in sorted(final_keys(catalog)):
        record = catalog[model_key]
        with np.load(
            fold_dir(record, 0, fold) / "grids" / f"{task}.npz", allow_pickle=False
        ) as data:
            model_plots(folder, data, setup, model_key, restricted=True, fold=fold, refresh=True)
    return 26


def refresh_lowo(workers):
    cases = [case for case in read(COMPARISON / "cases.json") if case["type"] == "development"]
    with ProcessPoolExecutor(max_workers=workers, initializer=init_renderer) as pool:
        count = 0
        for case, n in zip(cases, pool.map(refresh_lowo_case, cases), strict=True):
            count += n
            print(f"LOWO raster {case['key']} ({count} images)", flush=True)
    assert count == len(cases) * 13 * 2 == 936
    assert len(list((OUT[2] / "Entwicklungswerkstuecke/LOWO").rglob("*.png"))) == count
    write_raster_readme()


def render(workers):
    OUT[2].mkdir(exist_ok=True)
    cases = read(COMPARISON / "cases.json")
    with ProcessPoolExecutor(max_workers=workers, initializer=init_renderer) as pool:
        expected = 0
        for case, count in zip(cases, pool.map(render_case, cases), strict=True):
            expected += count
            print(f"Raster {case['key']} ({expected} images)", flush=True)
    assert expected == 2064 and len(list(OUT[2].rglob("*.png"))) == expected
    write(OUT[2] / "Aufgaben.csv", cases_to_rows(cases))
    write_raster_readme()


def write_raster_readme():
    markdown(
        OUT[2] / "README.md",
        """
# Rasterbilder der Studienarbeit

Einzelabbildungen im Format der ursprünglichen Studienarbeitsraster (180 × 90 mm, 600 dpi).

- [Messdaten](Entwicklungswerkstuecke/Messdaten) der 36 Entwicklungsaufgaben:
  beobachteter Flip-Anteil und gültige Klassenanzahlen.
- [Volltraining](Entwicklungswerkstuecke/Volltraining): 13 Modelle, Seed 0, Standardraster.
- [LOWO](Entwicklungswerkstuecke/LOWO): 13 Modelle, Seed 0, jeweils ausgeschlossenes Werkstück,
  vollständiges Prognoseraster von 1000 bis 6000 mbar und 20 bis 100 ms.
- [Validierungswerkstücke](Validierungswerkstuecke): sechs Kandidaten und zehn Aufgaben.

PFlip und Score sind separate PNG-Dateien. Die Empfehlung ist gelb, der analytische
SPS-Referenzdruck pink und Extrapolation relativ zum Trainingsbereich der jeweiligen Falte
schraffiert. Die LOWO-Raster enthalten auch Prognosen für ungemessene Einstellungen. Der
gelbe Marker zeigt die Restricted Recommendation auf tatsächlich gemessenen Einstellungen.
Der dargestellte Score wird auf dem vollständigen, feineren Prognoseraster berechnet.
Die LOWO-Kennzahlen im Ergebnisordner verwenden weiterhin ausschließlich die Restricted
Recommendation und mitteln über alle verfügbaren Seeds.
Validierungsraster zeigen Prognosen; die experimentellen Ergebnisse stehen noch aus.

[Aufgabenübersicht](Aufgaben.csv) mit Werkstücken, Aufgabenkennungen und relativen Bildordnern.
""",
    )


def cases_to_rows(cases):
    rows = []
    for case in cases:
        row = {
            "case": case["key"],
            "part": case["name"],
            "title": case["title"],
            "type": case["type"],
            "Messdaten": "",
            "Volltraining": "",
            "LOWO": "",
            "Validierung": "",
        }
        if case["type"] == "development":
            for kind in ("Messdaten", "Volltraining", "LOWO"):
                row[kind] = (
                    f"Entwicklungswerkstuecke/{kind}/{case['name']}/{development_folder_name(case)}"
                )
        else:
            row["Validierung"] = f"Validierungswerkstuecke/{case['name']}/{Path(case['key']).name}"
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "render", "refresh-lowo"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "refresh-lowo":
        refresh_lowo(args.workers)
    else:
        render(args.workers)
