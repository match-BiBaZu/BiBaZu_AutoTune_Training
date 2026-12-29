# BiBaZu AutoTune Training

Eigenständige Desktop-Anwendung für Datenerfassung, Datenprüfung und das Training
von Gaußprozess, Random Forest und einem MLP mit zwei versteckten Schichten
für zwei oder drei Flipklassen. Für die regulären Klassifikatoren stehen
**Reines ML (20 Merkmale)**, **Semi-PI (26 Merkmale)** und **Voll-PI (29 Merkmale)**
zum Vergleich zur Verfügung. Voll-PI ist der Standardmerkmalsatz. Die drei
**Residual Learning**-Modelle (GPR, MLPRegressor und RandomForestRegressor) nutzen
zusätzlich den analytischen SPS-Referenzdruck und lernen Wahrscheinlichkeitsresiduen.
Die Probit-OvR- und Logit-Residualmodelle bleiben unter **Weitere Residual-Ansätze**
verfügbar. Die [gemeinsame Residual-Regressionsarchitektur](docs/residual_learning.md)
dokumentiert die Mathematik, Hyperparameter, Speicherung und Validierung.
Die [zwölf regulären Modellkonfigurationen](docs/model_configurations.md)
enthalten die final ausgewählten Einstellungen und Merkmalsgruppen.
Die normale Trainingsauswahl verwendet die ausgewogenen RF-/MLP-Einstellungen;
das Brier-optimierte Profil bleibt auswählbar. Die lokalen Ergebnisse der Studienarbeit
sind unter `data/model_runs/README.md` zusammengefasst.
Die genaue [Merkmalsaufteilung und Versuchsauswertung](docs/experiments.md#vergleich-ml-semi-pi-und-pi)
ist im Workflow dokumentiert.
Der Workflow und seine Tests
liegen in diesem Repository. AutoTune bleibt die gemeinsame Python-Abhängigkeit
für analytisches Modell, Geometrie, Poseauswahl und SPS-Dienst.

## Installation und Start

Python 3.11+ oder uv installieren. Die beiden Repositories liegen nebeneinander:

```text
Niklas_ws/
  BiBaZu_AutoTune/
  BiBaZu_AutoTune_Training/
  USBaZu_Baumer_Kamera_image_processing/
```

In `BiBaZu_AutoTune_Training`:

```powershell
./Setup.ps1
./Start.cmd
# Simulation ohne SPS, ADS-DLL und Kamera
./Start.cmd --demo
```

`Setup.ps1` erstellt die eigene `.venv` und installiert AutoTune als lokale
editierbare Abhängigkeit. Modelländerungen aus dem benachbarten AutoTune-Repo
werden damit direkt verwendet. Die Kopplung steht ausdrücklich in
`pyproject.toml`; es gibt keine Kopien des SPS- oder analytischen Modellcodes.
Ohne uv installiert Setup beide Pakete mit pip. Für eine Installation außerhalb
dieses Workspaces muss das passende AutoTune-Paket zuvor verfügbar sein.

## SPS, Kamera und bestehende Daten

Die Trainingsanwendung startet standardmäßig selbst den gemeinsamen fensterlosen
SPS-Dienst und verwendet dessen lokale HTTP-API. AutoTune und Training benutzen
dieselben Sitzungen und dieselbe Windows-Prozesssperre `Local\BiBaZuPlcControl`.
AutoTune, Drucktest und Pressure Control vor einer Messkampagne schließen.
Die Kameraverarbeitung bleibt in ihrer eigenen GUI und wird über HTTP verbunden.
Der direkte Videopfad im reservierten Versuchsordner bleibt unverändert.

```powershell
./Start.ps1 --vision-url http://127.0.0.1:8766
./Start.ps1 --pressure-url http://127.0.0.1:8765
./Start.ps1 --output-dir C:/Daten/Versuche
```

Neue Kampagnen werden standardmäßig unter `data/experiments` dieses Repos
gespeichert. Beim Verschieben des Programms werden keine Kampagnen, Videos oder
Prüfentscheidungen verschoben oder konvertiert. Bisherige Kampagnen bleiben unter
`BiBaZu_AutoTune/data/experiments` und lassen sich über **Kampagne öffnen** bzw.
**Kampagne wiederaufnehmen** weiterhin verwenden. Standardordner für Roadmap/STL
und gemeinsame Modellvorgaben bleiben in ihren bisherigen Benutzereinstellungen.

Der vollständige [Workflow](docs/experiments.md) beschreibt Aufzeichnung,
Klassifizierung, Datenprüfung und Modelltraining. Im Reiter **Modelltraining**
lassen sich Kampagnen mehrerer Bauteile zu einem Trainingsdatensatz kombinieren
und bis zu zwei Modelle gleichzeitig darauf trainieren.
Gespeicherte Modelle stehen in AutoTune unter **ML-Empfehlung …** zur Auswahl.

## Tests

```powershell
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m ruff check src tests
```

Tests verwenden Simulationen und steuern keine reale Anlage an. Ein realer
Anlagen-Probelauf nach der Umstellung prüft SPS-Verbindung, Kamera, eine kleine
Versuchsreihe und das Wiederaufnehmen einer bisherigen Kampagne.
