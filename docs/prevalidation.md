# Finale Entwicklungsvorvalidierung

Die finale Studienarbeit verwendet die zwölf regulären Modellkonfigurationen
mit ausgewogenen RF-/MLP-Standardparametern und zusätzlich den Brier-optimierten
Residual RF. Die verifizierten Ergebnisse liegen in `data/model_runs/04_LOWO_Vorvalidierung`.
Die experimentellen Empfehlungen, Versuchsplanung und Rasterbilder liegen in
`data/model_runs/05_Experimentelle_Validierung` beziehungsweise `03_Rasterbilder_Studienarbeit`.
Die ursprünglichen zehn Ergebnisordner werden vollständig auf Laufwerk D archiviert.

Die Aufbereitung aus den abgeschlossenen Läufen kann mit `tools/finalize_study.py prepare`
und `tools/finalize_study.py render` wiederholt werden. Die Skripte suchen die Quellen
im lokalen Ergebnisordner oder im Archiv unter `D:/Studienarbeit/Archiv_BiBaZu_AutoTune/model_runs`.

## Historischer Batch vom 28.12.2026

Der ursprüngliche Ablauf verwendete die zwölf Brier-optimierten Modellfabriken aus
[model_configurations.md](model_configurations.md) und die gemeinsame Residualarchitektur aus
[residual_learning.md](residual_learning.md). Die Vorbereitung liest die geprüfte lokale
Optimierungsbasis und baut die korrigierten Merkmale aus den archivierten Kampagnen neu auf.
Vor dem Fit müssen Versuchskennungen, Klassen, Gruppen und sämtliche Merkmale exakt identisch
sein. Erwartet werden 7.848 gültige Einzelversuche aus 37 Kampagnen an zehn Werkstücken,
ausschließlich Y-Flips. Die archivierten Offsets werden mit den analytischen Kandidaten abgeglichen.

### Ablauf des historischen Batches

In der Training-Anwendung stehen die bisherige werkstückbasierte Kreuzvalidierung und
Leave-One-Workpiece-Out zur Wahl. Die Berichte werden als validation.json bzw.
lowo_validation.json im jeweiligen Modellordner gespeichert.

Der archivierte Batch wurde offline mit dem eingefrorenen Quellcode ausgeführt.
Die folgenden Befehle dokumentieren den ursprünglichen Ablauf und die ehemaligen Pfade.

```powershell
$run = 'data/model_runs/2026-12-28_Finale_LOWO'
$source = 'data/model_runs/2026-12-26_Hyperparametervergleich/weight_comparison'
.\.venv\Scripts\python.exe -m bibazu_autotune_training.prevalidation $run --prepare $source --smoke
.\.venv\Scripts\python.exe -m bibazu_autotune_training.prevalidation $run
```

Der Smoke-Test verwendet je Fit 20 zufällig ausgewählte Trainingsbeispiele pro Klasse, die aus
der jeweiligen Trainingsfalte stammen. Die zehn Testfalten des Residual-RF bleiben vollständig.
Die Smoke-Ergebnisse liegen ausschließlich unter smoke/ und dienen der technischen Kontrolle.

280 LOWO-Fits ergeben sich aus 40 GP- und 240 RF-/MLP-Fits. Hinzu kommen zwölf getrennte finale
Fits auf allen Entwicklungsdaten mit Seed 0. Die Falten werden einmal erzeugt und für die Modelle
und Seeds wiederverwendet. Modelle werden für jeden Fit neu instanziiert. Die StandardScaler
werden beim jeweiligen Fit auf dessen Trainingsdaten angepasst. Die GP-Kernel beginnen mit den
festgelegten Standardwerten und werden im Rahmen des jeweiligen regulären Modellfits angepasst.

Der Batch verwendet bis zu drei parallele RF-/MLP-Prozesse mit jeweils einem BLAS-Thread.
GP-Fits laufen jeweils in einem eigenen Prozess mit bis zu acht (GPC) bzw. vier (GPR)
BLAS-Threads. Der Speicher des GP-Prozesses wird nach Abschluss freigegeben.
Bei jedem abgeschlossenen Fit liegen fit.json, result.json und gegebenenfalls OOF-/Rasterdaten
und das Modell vor. Die lokalen LOWO-Checkpoints werden mit Joblib komprimiert gespeichert.
Die zwölf finalen Artefakte werden in das bestehende produktive Skops-Format exportiert.
Eine Prozesssperre schützt den Batch und einzelne Modell-Fold-Seed-Kombinationen vor
gleichzeitiger Wiederholung. Für eine Fortsetzung denselben Ergebnisordner verwenden.
Abgeschlossene Fits werden übersprungen. Bei einem gespeicherten Fit kann die Auswertung
aus dem Checkpoint wiederaufgenommen werden.

Der lokale Supervisor in tools/supervise_prevalidation.py wartet auf den aktiven Batch,
prüft die vollständige Ergebniserzeugung und setzt bei einem vorzeitigen Prozessende die
ausstehenden Fits mit dem eingefrorenen Quellcode fort. Er protokolliert Wiederanläufe
in separaten Dateien und versucht maximal drei Wiederanläufe.

## Restricted Parameter Recommendation

Eine Aufgabe umfasst den STL-Hash, Ausgangs- und Zielquaternion sowie vorhandene Posen-IDs,
Drehachse und vorzeichenbehafteten Winkel, Düsenmontage und -auswahl, Offset, Bandgeschwindigkeit,
Verzögerung, analytische Konfiguration, Dichte und Klassifikationsbedingungen. Quaternionen werden
vor der Gruppierung auf eine eindeutige Vorzeichenrepräsentation gebracht. Nur identische
Aufgabenschlüssel werden kampagnenübergreifend zusammengeführt.

Pro Aufgabe wird die kartesische Kombination der archivierten Druck- und Impulsachsen
modellbasiert bewertet, einschließlich zusätzlicher archivierter Druckwerte. Die Freigabemaske
enthält ausschließlich Einstellungen mit mindestens einem gültigen Einzelversuch. Das
analytisch vorbestimmte und auf SPS-Auflösung gerundete Offset bleibt fest.

Der unveränderte produktive Score besteht aus 90 % P(flipped), 8 % mittlerer Flipwahrscheinlichkeit
der verfügbaren acht Nachbarzellen sowie je 1 % Druck- und Impulspräferenz. Letztere sind über
die produktiven SPS-Grenzen normiert. Die Rangfolge wird nach absteigendem Score, aufsteigendem
Druck und aufsteigender Impulsdauer bestimmt. Top 1 ist das erste zulässige Paar in dieser
Rangfolge. Für Top 3 werden weitere Paare in der Rangfolge gewählt, deren Chebyshev-Abstand in
Rasterindizes zu sämtlichen bereits ausgewählten Paaren größer als eins ist. Wenn keine drei
solchen Paare existieren, ist die Zahl der Empfehlungen und der Grund als Teilstatus gespeichert.

Die Klassenzahlen werden erst nach dem Ranking zur Auswertung verwendet. Die relative
Häufigkeit der Klasse flipped und die höchste beobachtete Quote im zulässigen Suchraum ergeben
den Regret als Differenz in Anteilen. Top 3 ist die retrospektive beste Quote unter den
ausgewählten Einstellungen. Fehlende Empfehlungen werden mit Status und Ursache ausgegeben.
Mittelwerte der Quoten und Regrets basieren auf Aufgaben mit verfügbarer Empfehlung. Anzahl
und Anteil der fehlenden Aufgaben sind separat nachvollziehbar. Die Quoten beruhen auf
begrenzten Versuchswiederholungen.

## Ergebnisse und Wiederverwendung

- data/dataset.json dokumentiert Datenabgleich, Kampagnen, Aufgaben, Klassenzahlen, Falten,
  Merkmalsdefinition und die analytische Grundlage. trials.npz und trials.csv enthalten die
  eindeutige Trial-Zuordnung.
- data/tasks/*.npz enthält pro Aufgabe die tatsächlichen Versuchsachsen, alle Merkmalszeilen,
  die experimentellen Klassenzahlen und Wahrscheinlichkeiten, die Referenzdruckkurven und
  die gültige Suchraummaske. Die produktive Standard-Heatmap (1000–6000 mbar in 100-mbar-Schritten,
  20–100 ms in 10-ms-Schritten) ist zusätzlich als plot_features sowie plot_pressures und
  plot_durations abgelegt. Druckschnitte können auf beiden vorhandenen Impulsachsen ausgewertet
  werden.
- fits/lowo/ enthält pro Modell, Seed und Falte oof.npz, grids/*.npz,
  recommendations.json, tasks.json, fit.json, result.json und den lokalen Modellcheckpoint.
  Residualmodelle speichern physikalischen Prior, Korrektur, rekonstruierte Rohvorhersage,
  finale Wahrscheinlichkeiten und euklidische Projektionsdistanzen. Die Klassenreihenfolge
  ist flipped, not_flipped, overflipped. NPZ speichert die numerischen Werte verlustfrei.
- fits/final/ enthält die zwölf separat gefitteten, produktiv ladbaren Modelle mit
  Trainingssnapshot und Metadaten.
- environment.json und source/ dokumentieren die beiden Git-Stände, den Arbeitsstand,
  die Softwareversionen, Modellparameter, Seeds und den eingefrorenen Quellcode.
- status.json enthält abgeschlossene, ausstehende und fehlgeschlagene Fits.
  Die Prozessausgabe und einzelne errors.log-Dateien dokumentieren Fehler und Fortschritt.
- summary/ enthält die vollständigen OOF-Vorhersagen als CSV, die aggregierten
  Vorhersage- und Empfehlungsmetriken als CSV und JSON, die kompakten Tabellen
  overview.csv und README.md sowie exemplarische Kontrollgrafiken.

Die Auswertung berücksichtigt jeden Seed einzeln und bildet Mittelwerte der Metriken nach
Seed. Wahrscheinlichkeiten werden nicht über Seeds gemittelt. Die Metriken werden über
Einzelversuche, Werkstück, Kampagne, Aufgabe und 90°-/180°-Winkelgruppe berechnet. Der
werkstücksgemittelte Wert gewichtet alle Werkstücke gleich. Die Werkstückstandardabweichung
basiert auf den werkstückweisen Kennzahlen innerhalb eines Seeds. Die Seedstandardabweichung
basiert auf der entsprechenden Kennzahl aus den vollständigen Seeds. Beide verwenden
Populationstandardabweichungen (ddof=0). Der Multiclass-Brier summiert die drei quadrierten
Klassenfehler je Versuch und mittelt über Versuche. Eine Projektion gilt ab einer Distanz
größer 10^-12 als notwendig. Die relative Flip-Brier-Verbesserung bezieht sich auf das
Pure-ML-Modell derselben Modellfamilie.

Eine erneute Auswertung aus gespeicherten Daten ist mit dem folgenden Befehl möglich.

```powershell
.\.venv\Scripts\python.exe -m bibazu_autotune_training.prevalidation $run --report
```

Nach der RF-/MLP-Phase wird ein Zwischenbericht erstellt. Nach der GP-Phase wird die
Übersicht automatisch aktualisiert. Unvollständige Modell-Seed-Kombinationen erscheinen in
den Einzelvorhersagen, aggregierte Metriken erfordern eine vollständige OOF-Abdeckung.

## Historischer Vergleich der beiden Hyperparameterprofile (29.12.2026)

Der Vergleich verwendet zwölf Brier-optimierte Standardmodelle und sieben zusätzliche
 ausgewogene Modelle. Das ausgewogene Residual-MLP entspricht dem Standardmodell und wird
unter beiden Vergleichsrollen mit derselben Modell-ID geführt. Die festgelegten Parameter
stehen in [model_configurations.md](model_configurations.md).

Die ursprüngliche Untersuchung liegt nach der Archivierung in
`D:/Studienarbeit/Archiv_BiBaZu_AutoTune/model_runs/2026-12-29_Experimenteller_Modellvergleich`.
Der Supervisor wartet auf die vollständig abgeschlossene GP-Vorvalidierung, bevor er weitere
Fits oder umfangreiche Rasterprognosen startet. Drei bereits trainierte ausgewogene Seed-0-Modelle
werden nach Abgleich der Datenbasis, Merkmalsdefinition und Parameter wiederverwendet. Die vier
noch fehlenden direkten Modelle werden einmal auf sämtlichen 7.848 Entwicklungsversuchen gefittet.
Die zwölf vorhandenen finalen Artefakte werden in eine separate Modellbibliothek kopiert.

Für die RF-/MLP-Modelle werden die gespeicherten CV5- und LOWO-OOF-Vorhersagen aller drei Seeds
verwendet. Der Export verifiziert die Falten, Versuchszuordnung und exakten Einstellungen.
Die GP-Modelle erhalten ihren LOWO-Bericht aus der laufenden ursprünglichen Validierung mit Seed 0.
Die Anwendungsberichte enthalten Einzelkennzahlen und Konfusionsmatrizen für Seed 0 sowie die
werkstücksgemittelten Empfehlungskennzahlen über alle verfügbaren Seeds. Bei einem erneut
angeforderten identischen Validierungslauf werden diese Berichte anhand der SHA-256-Prüfsummen
des Modellartefakts und des Trainingssnapshots wiederverwendet.

Der Export legt die gekennzeichneten Skops-Artefakte, Berichte, numerischen Raster, Abbildungen
und Vergleichstabellen getrennt ab. Bei `--publish` werden die geprüften Modelle zusätzlich in
die normale Modellbibliothek übernommen. Bereits vorhandene Artefakte derselben ID werden anhand
der Prüfsummen abgeglichen. Der Export überschreibt keine vorhandenen Modelle oder Berichte.

Die vollständigen Entwicklungsraster betreffen 36 Reorientierungsaufgaben der zehn Werkstücke
mit experimenteller Referenz und Restricted Recommendation. Die zehn vorab festgelegten
Validierungsaufgaben werden auf dem gemeinsamen produktiven Standardraster bewertet.
Ihre Prognosen können später mit den unabhängigen Experimenten verglichen werden.

Der historische Supervisor protokollierte den Fortschritt in `status.json` und `supervisor_status.json`.
Die folgende Anweisung dokumentiert seinen ursprünglichen Aufruf vor der Archivierung.

```powershell
.\.venv\Scripts\python.exe -u data/model_runs/2026-12-29_Experimenteller_Modellvergleich/supervise_comparison.py --publish
```
