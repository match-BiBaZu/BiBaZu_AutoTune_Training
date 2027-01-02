# Finale Konfiguration der zwölf regulären ML-Modelle

## Finale Profile für die Studienarbeit (29.12.2026)

Die ausgewogenen Konfigurationen aus der zweiten explorativen HPO sind die Standardwerte
für zukünftige RF- und MLP-Fits. Alle zwölf Brier-Referenzmodelle und sieben davon abweichende
ausgewogene Modelle sind als 19 gespeicherte Konfigurationen verfügbar. Die GP- und
Residual-MLP-Einstellungen sind in beiden Profilen identisch.

| Modellfamilie | Ansätze | Standard (ausgewogen) | Brier-optimiert |
|---|---|---|---|
| RFC | Pure ML, Semi-PI, Full-PI | 150 Bäume, Tiefe 5, `min_samples_leaf=10`, `max_features=0.5` | 300 Bäume, unbegrenzte Tiefe, `min_samples_leaf=20`, `max_features=0.5` |
| MLPC | Pure ML, Semi-PI, Full-PI | `(32, 16)`, `alpha=300` | `(32, 16)`, `alpha=100` |
| RFR | Residual PI | 150 Bäume, Tiefe 20, `min_samples_leaf=40`, `max_features="sqrt"` | 600 Bäume, Tiefe 10, `min_samples_leaf=2`, `max_features=0.25` |
| MLPR | Residual PI | `(64, 32)`, `alpha=300` | identisch |
| GPC und GPR | Alle regulären GP-Ansätze | unverändert | identisch |

Die sieben Ergänzungen verwenden dieselben vollständigen Merkmalsdefinitionen, Bibliotheksklassen,
Vorverarbeitung und denselben physikalischen Prior wie die jeweiligen Standardmodelle. Bei der
Auswahl wurde aus den fünf Top-1-Kandidaten und beiden Referenzen die höchste werkstücksgemittelte
CV5-Top-1-Erfolgsquote bei einem Flip-Brier-Score von höchstens Brier-Referenzwert + 0,005 gewählt.
Maßgeblich war der Mittelwert über die Seeds 0, 1 und 2. Die Auswahl wurde vor LOWO festgelegt.

Das Hyperparameterprofil ist in der Training-Anwendung gesondert auswählbar. Standard verwendet
die ausgewogenen RFC-, MLPC- und RFR-Parameter und die unveränderten übrigen Modellparameter.
Gespeicherte Modelle werden über ihren Namen und das Profil
in Modellverwaltung, Validierung und Empfehlung unterschieden. Der produktive Auswahlscore und
die Berechnung der Referenzdrücke gelten für beide Profile gleichermaßen.

Die Ergebnisse der beiden Optimierungsstufen liegen in `data/model_runs/01_Brier_Optimierung`
und `data/model_runs/02_Ausgewogene_Optimierung`. Die finale LOWO-Vorvalidierung umfasst zwölf
reguläre Modelle mit den Standardparametern und den Brier-optimierten Residual RF.
Der experimentelle Vergleich umfasst Pure ML RF, Full-PI RF, Residual RF, Residual MLP,
Residual GP und Brier-optimierten Residual RF. Die 19 Modellartefakte wurden mit Seed 0 auf
dem vollständigen Entwicklungsdatensatz trainiert. Siehe [prevalidation.md](prevalidation.md).

## Brier-optimierte Basis (28.12.2026)

Stand 28.12.2026. Grundlage sind die Ergebnisse in
`data/model_runs/01_Brier_Optimierung/Hyperparameter_und_Ergebnisse.csv`.
Die explorative Auswahl umfasst 7.848 Einzelversuche aus 37 Kampagnen mit zehn
Werkstücken, fünf identische werkstückbasierte Kreuzvalidierungsfalten und
insgesamt 261 Modellvalidierungen. Die stochastischen Kandidaten wurden mit
den Zufallsstarts 0, 1 und 2 verglichen. Die produktive Konfiguration
verwendet `random_state=0`. Das abschließende Training und die Evaluation
erfolgen separat. Die folgenden Tabellen dokumentieren die finalen Standardwerte.

## 1. Modellübersicht

| Ansatz | Modell | Bibliotheksklasse | Merkmale | Vorverarbeitung |
|---|---|---|---:|---|
| Pure ML | GPC | `sklearn.gaussian_process.GaussianProcessClassifier` | 20 | StandardScaler |
| Pure ML | MLPC | `sklearn.neural_network.MLPClassifier` | 20 | StandardScaler |
| Pure ML | RFC | `sklearn.ensemble.RandomForestClassifier` | 20 | keine Skalierung |
| Semi-PI | GPC | `sklearn.gaussian_process.GaussianProcessClassifier` | 26 | StandardScaler |
| Semi-PI | MLPC | `sklearn.neural_network.MLPClassifier` | 26 | StandardScaler |
| Semi-PI | RFC | `sklearn.ensemble.RandomForestClassifier` | 26 | keine Skalierung |
| Full-PI | GPC | `sklearn.gaussian_process.GaussianProcessClassifier` | 29 | StandardScaler |
| Full-PI | MLPC | `sklearn.neural_network.MLPClassifier` | 29 | StandardScaler |
| Full-PI | RFC | `sklearn.ensemble.RandomForestClassifier` | 29 | keine Skalierung |
| Residual PI | GPR | `sklearn.gaussian_process.GaussianProcessRegressor` | 30 (28 im Regressor) | StandardScaler für 28 |
| Residual PI | MLPR | `sklearn.neural_network.MLPRegressor` | 30 (28 im Regressor) | StandardScaler für 28 |
| Residual PI | RFR | `sklearn.ensemble.RandomForestRegressor` | 30 (28 im Regressor) | keine Skalierung |

Die neun direkten Klassifikatoren verwenden je Modellfamilie gemeinsame
Hyperparameter. Die drei Residualmodelle stellen über
`ResidualGaussianProcessRegressorClassifier`,
`ResidualMLPRegressorClassifier` und `ResidualRandomForestClassifier`
dieselbe Klassifikatorschnittstelle bereit. Die beiden historischen Ansätze
Probit-GP und Logit-MLP stehen weiterhin gesondert zur Verfügung und sind
kein Teil der zwölf regulären Konfigurationen.

| Modell | Modellkennung |
|---|---|
| GPC | `gp_physics_classifier` |
| MLPC | `deep_mlp_classifier` |
| RFC | `random_forest_classifier` |
| GPR | `residual_gp_regressor_classifier` |
| MLPR | `residual_mlp_regressor_classifier` |
| RFR | `residual_rf_classifier` |

## 2. Eingangsmerkmale

Die Merkmale werden für jeden Versuch aus den bestätigten SPS-Sollwerten,
der archivierten STL, der Ausgangspose, dem gewählten Aufbau und den
gespeicherten analytischen Einstellungen berechnet. Bei der Empfehlung
wird dieselbe Merkmalsdefinition auf die möglichen Druck- und
Impulsdauerkombinationen angewendet. Die verbindliche Spaltenreihenfolge
steht in `BiBaZu_AutoTune/src/bibazu_autotune/ml/features.py`.

| Ansatz | Merkmalsversion | Anzahl |
|---|---|---:|
| Pure ML | `ml-fill-2x2x2-axis-v2` | 20 |
| Semi-PI | `semi-pi-fill-2x2x2-axis-v2` | 26 |
| Full-PI | `physics-fill-2x2x2-axis-v4` | 29 |
| Residual PI | `residual-fill-2x2x2-axis-v4` | 30 |

### Pure ML (20)

| Merkmal | Bedeutung | Einheit |
|---|---|---|
| `pressure_mbar` | Drucksollwert der SPS | mbar |
| `pulse_duration_ms` | Impulsdauer | ms |
| `target_angle_deg` | Betrag des Zieldrehwinkels | ° |
| `offset_mm` | Düsenoffset | mm |
| `conveyor_speed_mm_per_sec` | Bandgeschwindigkeit | mm/s |
| `delay_ms` | Verzögerung | ms |
| `rotation_axis_x`, `rotation_axis_y`, `rotation_axis_z` | One-Hot-Kodierung der Drehachse (3) | 0 oder 1 |
| `fill_h{0,1}_q{0,1}_l{0,1}` | Materialfüllgrade der acht Teilvolumina (8) | 0 bis 1 |
| `length_mm`, `width_mm`, `height_mm` | STL-Ausdehnung entlang Anlagen-X, -Y und -Z in der Ausgangspose (3) | mm |

Die acht Füllgrade beschreiben den Materialanteil in einem 2×2×2-Raster
des orientierten Werkstücks. H zeigt vom Band weg, L folgt dem
vorzeichenbehafteten Drehkommando, Q ergibt sich aus H × L. Die aktuelle
Berechnung verwendet die korrigierte Schnittgeometrie der STL.

### Semi-PI (20 + 6)

| Zusätzliches Merkmal | Bedeutung | Einheit |
|---|---|---|
| `mass_kg` | Masse | kg |
| `inertia_axis_kg_m2` | Trägheitsmoment an der Kippachse | kg m² |
| `delta_h_m` | Hubhöhe des Schwerpunkts | m |
| `lever_arm_m` | wirksamer Hebelarm | m |
| `area_eff_m2` | effektive Düsenwirkfläche | m² |
| `tipping_edge_length_mm` | Länge der ersten Kippkante | mm |

### Full-PI (26 + 3)

| Zusätzliches Merkmal | Bedeutung | Einheit |
|---|---|---|
| `analytical_gauge_mbar` | analytischer Überdruck für die erste Kippkante und Impulsdauer | mbar |
| `pressure_difference_mbar` | SPS-Sollwert minus analytischer SPS-Referenzdruck | mbar |
| `pressure_ratio` | SPS-Sollwert geteilt durch analytischen SPS-Referenzdruck | 1 |

Der in den relativen Merkmalen verwendete Referenzdruck ergibt sich aus dem
analytischen Druckmodell und der Druckskalierung der Kampagne (bzw. des
gespeicherten Modellstands für die Empfehlung). Bei der impulsdauerabhängigen
Kalibrierung werden die Koeffizienten für die jeweilige Impulsdauer interpoliert.
Ein älterer Modellstand mit einem einzigen Koeffizientenpaar verwendet dieses
auch für 20 und 30 ms.
Die Druckdifferenz ist $p_{\mathrm{set}}-p_{\mathrm{ref}}$ und das Verhältnis
$p_{\mathrm{set}}/p_{\mathrm{ref}}$; bei einer nichtpositiven Referenz ist das
Verhältnis null.

### Residual PI (29 + 1)

`reference_sps_mbar` übergibt den analytischen SPS-Referenzdruck der ersten
Kippkante in mbar explizit an den gemeinsamen Prior. Die Merkmalsselektion
entfernt `analytical_gauge_mbar` und `reference_sps_mbar` vor dem inneren
Regressor, der somit 28 Merkmale einschließlich der relativen Druckmerkmale
erhält. Der Prior berechnet seine Wahrscheinlichkeiten aus den unskalierten
Druckwerten. Der Referenzfaktor c wirkt ausschließlich in dieser Berechnung.

## 3. Gemeinsame Vorverarbeitung und Zielgrößen

Einzelversuche mit bestätigten Sollwerten und gültiger automatischer oder
manueller Flipklasse bilden die Trainingsbeobachtungen. Simulierte und
ungültige Versuche werden ausgeschlossen. Die Klassen sind `not_flipped`,
`flipped` und `overflipped`. Eine nicht beobachtete Klasse wird bei der
Auswertung entsprechend gekennzeichnet.

GPC, MLPC, GPR und MLPR verwenden
`sklearn.preprocessing.StandardScaler(copy=True, with_mean=True, with_std=True)`.
Jede Merkmalsspalte wird anhand ihres Trainingsmittelwerts und ihrer
Standardabweichung transformiert,
$x'_j=(x_j-\mu_j)/s_j$. Für konstante Merkmale verwendet sklearn den
Skalierungsfaktor 1. Die aktuellen RF-Merkmalsversionen verwenden direkt
die unskalierten Merkmale. Die Kreuzvalidierung passt die Skalierungsstatistik
in jeder Falte ausschließlich auf deren Trainingsdaten an.

Die direkten Klassifikatoren lernen aus den diskreten Klassenlabels. Die
Residual-Regressoren lernen gemeinsam die Korrekturen aller beobachteten
Klassen. Alle Modelle liefern die Wahrscheinlichkeiten in der
gespeicherten Klassenreihenfolge.

## 4. Direkte Klassifikatoren

### GPC

| Parameter | Wert |
|---|---|
| Kernel | `ConstantKernel(1.0, (0.01, 100)) * RBF(1.0, (0.01, 100))` |
| `optimizer` | `fmin_l_bfgs_b` (L-BFGS-B) |
| `n_restarts_optimizer` | 0 |
| `multi_class` | `one_vs_rest` |
| `max_iter_predict` | 100 |
| `warm_start`, `copy_X_train` | False, True |
| `random_state`, `n_jobs` | 0, 1 |

Der isotrope RBF-Kernel berechnet auf standardisierten Merkmalen
$k(x,x')=C\exp(-\lVert x-x'\rVert^2/(2\ell^2))$.
Die binären GP-Klassifikatoren verwenden jeweils die logistische Linkfunktion
und die Laplace-Approximation der latenten Posteriorverteilung. Bei drei
Klassen wird je Klasse ein One-vs-Rest-Klassifikator angepasst; die
binären positiven Wahrscheinlichkeiten werden anschließend gemeinsam auf
Summe 1 normiert. Die Kernelparameter werden innerhalb der angegebenen
Grenzen über die approximierte marginale Log-Likelihood optimiert.
Das Trainingsregister begrenzt GP-Fits auf 10.000 Versuche.

### MLPC

| Parameter | Wert |
|---|---|
| `hidden_layer_sizes` | (32, 16) |
| `activation`, `solver` | tanh, lbfgs |
| `alpha` | 300 |
| `max_iter`, `max_fun`, `tol` | 2000, 15000, 1e-4 |
| `random_state` | 0 |
| `warm_start`, `early_stopping`, `verbose` | False, False, False |

Die beiden versteckten Schichten berechnen
$h_l=\tanh(W_lh_{l-1}+b_l)$. Die Ausgabeschicht verwendet bei drei
Klassen Softmax, bei zwei Klassen die logistische Funktion. Die
Klassifikator-Zielfunktion besteht aus der mittleren Kreuzentropie und dem
L2-Term $\alpha/(2N)\sum_l\lVert W_l\rVert_F^2$ mit $N$ Trainingsversuchen.
L-BFGS optimiert die Gewichte und Biases auf dem gesamten Trainingssatz.

### RFC

| Parameter | Wert |
|---|---|
| `n_estimators` | 150 |
| `min_samples_leaf` | 10 |
| `max_features` | 0.5 |
| `max_depth` | 5 |
| `criterion` | gini |
| `bootstrap` | True |
| `random_state`, `n_jobs` | 0, 1 |

Jeder Entscheidungsbaum wird auf einem Bootstrap-Sample trainiert.
Je Aufteilung wird eine zufällige Teilmenge von 50 % der Merkmale
berücksichtigt (scikit-learn rundet auf mindestens ein Merkmal ab).
Die Gini-Unreinheit eines Knotens mit Klassenanteilen $q_k$ ist
$1-\sum_k q_k^2$. Aufteilungen maximieren die gewichtete Reduktion der
Unreinheit. Die Klassenverteilung im erreichten Blatt liefert die
Baumwahrscheinlichkeit. Die Vorhersage des Forest ist das arithmetische
Mittel der Baumwahrscheinlichkeiten.

## 5. Residual-Regressionsarchitektur

Die drei Residualmodelle nutzen dieselbe vollständig physikalische
Basisverteilung. Mit der Standardnormalverteilungsfunktion $\Phi$ gilt

$$
z=a\tanh\left(\frac{p_{\mathrm{set}}-c\,p_{\mathrm{ref}}}{b}\right),
\qquad P_{\mathrm{tip}}=\Phi(z),
$$

$$
P_{\mathrm{phys}}=
\left[1-P_{\mathrm{tip}},\ (1-\varepsilon)P_{\mathrm{tip}},
\varepsilon P_{\mathrm{tip}}\right].
$$

Die Implementierung berechnet $1-\Phi(z)$ numerisch stabil als $\Phi(-z)$.

| Parameter | Standardwert | Bedeutung |
|---|---:|---|
| `prior_a` | 2 | Probit-Skalierung und Sättigungsgrenze |
| `prior_b` | 2000 mbar | Breite des Druckübergangs |
| `prior_c` | 1 | einstellbarer Referenzdruckfaktor |
| `prior_epsilon` | 0.02 | Anteil der Überdrehung im Tippereignis des Priors |

Am Referenzdruck mit c=1 ergibt sich die Basisverteilung [0.50, 0.49, 0.01].
Im Zweiklassenfall `not_flipped`/`flipped` ergibt sich
$[\Phi(-z),\Phi(z)]$. Im Zweiklassenfall `flipped`/`overflipped`
ist die Basisverteilung [0.5, 0.5].

Aus jedem beobachteten Klassenlabel $y_i$ entsteht der Zielvektor

$$
r_i=\operatorname{onehot}(y_i)-P_{\mathrm{phys}}(x_i).
$$

Der Regressor schätzt die bedingte mittlere Korrektur $\hat r(x)$.
Die Rohvorhersage wird euklidisch auf den Wahrscheinlichkeitssimplex
$\Delta_K=\{q\mid q_k\geq0,\ \sum_{k=1}^Kq_k=1\}$ projiziert.

$$
P_{\mathrm{final}}(x)=
\underset{q\in\Delta_K}{\arg\min}
\lVert q-(P_{\mathrm{phys}}(x)+\hat r(x))\rVert_2^2.
$$

Die gemeinsame Implementierung und die mathematischen Einzelheiten stehen
in [residual_learning.md](residual_learning.md). Die vier Priorparameter
werden beim Fit gespeichert und bei der Auswertung beibehalten.

### GPR

| Parameter | Wert |
|---|---|
| Kernel | `ConstantKernel(1.0, (0.01, 100)) * RBF(1.0, (0.01, 100))` |
| `noise_variance` | 5.0 |
| `jitter` | 1e-8 |
| `alpha` des GPR | 5.00000001 |
| `optimizer`, `n_restarts_optimizer` | fmin_l_bfgs_b, 0 |
| `normalize_y`, `copy_X_train`, `n_targets` | False, True, None |
| `random_state` | 0 |

Der GPR verwendet denselben Kerneltyp wie der GPC. Die Matrix $R$
enthält die Residualtargets sämtlicher Klassen. Mit der Grammatrix
$K(X,X)$ und dem Kovarianzvektor $k_*$ ergibt sich der Posterior-Mittelwert

$$
\hat r(x_*)=k_*^\top
\left[K(X,X)+(5.0+10^{-8})I\right]^{-1}R.
$$

sklearn optimiert einen gemeinsamen Kernel anhand der Summe der
marginalen Log-Likelihoods aller Ausgaben. Der Prior der GP-Korrektur
hat Mittelwert null. Die Vorhersage nutzt den Posterior-Mittelwert.
Die feste Beobachtungsvarianz wirkt als Regularisierung und Glättung.
Der Wert 5.0 war der obere Rand der ergänzenden explorativen Suche.
Der kleine Jitter stabilisiert die numerische Faktorisierung.
Die GP-Trainingsgrenze beträgt 10.000 Versuche.

### MLPR

| Parameter | Wert |
|---|---|
| `hidden_layer_sizes` | (64, 32) |
| `activation`, `solver` | tanh, lbfgs |
| `loss` | squared_error |
| `alpha` | 300 |
| `max_iter`, `max_fun`, `tol` | 2000, 15000, 1e-4 |
| `random_state` | 0 |
| `warm_start`, `early_stopping`, `verbose` | False, False, False |

Die versteckten Schichten berechnen Tanh-Aktivierungen. Die Ausgabeschicht
ist linear (identity) und hat eine Einheit je beobachteter Klasse.
Die ausgewertete scikit-learn-Zielfunktion ist

$$
L=\frac{1}{2NK}\sum_{i=1}^{N}\sum_{k=1}^{K}(\hat r_{ik}-r_{ik})^2
+\frac{\alpha}{2N}\sum_l\lVert W_l\rVert_F^2.
$$

Bei mehreren Ausgaben wurde in scikit-learn 1.9.1 eine Abweichung
zwischen der Skalierung des Daten-Loss und des Daten-Gradienten festgestellt.
Sie ist mit einer numerischen Gradientenprüfung in
[residual_learning.md](residual_learning.md#befund-zur-multi-output-gradientenskalierung)
dokumentiert. Das produktive Modell verwendet die unveränderte
Bibliotheksimplementierung.

### RFR

| Parameter | Wert |
|---|---|
| `n_estimators` | 150 |
| `min_samples_leaf` | 40 |
| `max_features` | sqrt |
| `max_depth` | 20 |
| `criterion` | squared_error |
| `bootstrap` | True |
| `random_state`, `n_jobs` | 0, 1 |

Der RandomForestRegressor verwendet die mittlere Varianz der beobachteten
Residuen über die Ausgabespalten als Aufteilungskriterium. Jedes Blatt
speichert den mittleren Residualvektor seiner Beobachtungen. Die
Vorhersage mittelt die Vektoren der 150 Bäume. Die gemeinsame
Simplexprojektion stellt gültige Klassenwahrscheinlichkeiten sicher.

Für beide RF-Modelle gelten zudem die bisherigen sklearn-Standardwerte
`min_samples_split=2`, `min_weight_fraction_leaf=0`,
`max_leaf_nodes=None`, `min_impurity_decrease=0`, `ccp_alpha=0`,
`max_samples=None`, `monotonic_cst=None`, `oob_score=False`,
`warm_start=False`, `verbose=0`; für RFC gilt `class_weight=None`.
Für beide MLP-Modelle gelten die bisherigen Standardwerte für die
Parameter stochastischer Solver. Bei L-BFGS beeinflussen Einstellungen
wie Batchgröße, Lernrate und Momentum den gewählten Solver nicht.

## 6. Training, Speicherung, Validierung und Empfehlung

Die Modellfabriken in `bibazu_autotune_training/physics_informed_features/`
und `bibazu_autotune_training/residual_learning/` werden über
`training_registry.py` verwendet. Die Laufzeitimplementierungen der
Residualmodelle liegen unter `bibazu_autotune/ml/residual_learning/`.

Die Artefakte enthalten den gefitteten Schätzer als skops-Datei,
Merkmalsversion, Klassen, Bibliotheksversionen, Trainingssnapshot,
Fit- und Validierungsinformationen. Bei Residual-Regressoren werden
die Prior- und Regressorparameter sowie die ggf. verwendete Skalierung
und der optimierte GPR-Kernel gespeichert. Die Kreuzvalidierung klont
die gespeicherte Konfiguration als ungefitte Vorlage und verwendet
`GroupKFold` mit bis zu fünf Falten vollständiger Werkstücke. Jede
Beobachtung erhält genau eine Out-of-Fold-Vorhersage. Zu den Kennzahlen
gehören Flip-Brier-Score, Multiclass-Brier, Log Loss und Accuracy.
Externe Validierung wertet das gespeicherte Modell an weiteren
Werkstücken aus. Die explorativ ausgewählten Kennzahlen sind
Auswahlergebnisse und die abschließende Evaluation steht aus.

Die Parameterempfehlung berechnet auf dem gewählten Druck-/Impulsraster
$P(\mathrm{flipped})$. Der Auswahlscore berücksichtigt die
Flipwahrscheinlichkeit der Zelle (90 %), den Mittelwert ihrer
verfügbaren Nachbarzellen (8 %) und die linear auf den zulässigen
Parameterbereich normierten Präferenzen für kleinen Druck und kurze
Impulsdauer (je 1 %). Die bestbewertete Rasterzelle liefert die Empfehlung.
Die Merkmalsversion und analytische Berechnungsgrundlage des gespeicherten
Modells bestimmen die Eingaben.

## 7. Konvergenzwarnungen und technische Prüfung

Die archivierten Validierungen der final empfohlenen Einstellungen
zeigen folgende Auffälligkeiten.

| Modell | Ergebnis der Warnungsanalyse |
|---|---|
| GPC Pure ML | 10 Kernelgrenzen-Warnungen in fünf Falten |
| GPC Semi-PI | 10 Kernelgrenzen-Warnungen in fünf Falten |
| GPC Full-PI | 13 Kernelgrenzen-Warnungen in fünf Falten |
| MLPR | 10 L-BFGS-Warnungen bei 15 Fits (fünf Falten × drei Zufallsstarts) |

Alle 33 GPC-Warnungen betreffen den oberen Grenzwert 100 des
ConstantKernel. Für die beobachteten Läufe liegt die optimierte
Konstante an der Grenze des zugelassenen Suchintervalls. Ein
Optimierungsabbruch wurde in diesen Berichten nicht protokolliert.
Die bisherigen GPC-Validierungskennzahlen wurden reproduziert.
Der festgelegte Kernel und seine Grenzen bleiben für die abschließende
Evaluation erhalten.

Beim MLPR endete L-BFGS in zehn Falten mit Status 2 (ABNORMAL)
nach 25 bis 36 Iterationen. Die dokumentierte
Multi-Output-Gradienteninkonsistenz ist ein möglicher Einflussfaktor.
Ein unmittelbarer kausaler Nachweis für die einzelnen Abbrüche liegt
noch nicht vor. Die ausgegebenen Wahrscheinlichkeiten waren endlich
und nach der Projektion gültig. Der Flip-Brier-Score der drei
Zufallsstarts betrug 0.159051, 0.159050 und 0.159516 (Mittelwert
0.159206). Die geringe Streuung stützt die Reproduzierbarkeit der
empirischen Ergebnisse. Die Konvergenz im mathematischen Sinn bleibt
eine Einschränkung. Eine Erhöhung des Iterationslimits allein löst
den vorzeitigen Status-2-Abbruch nicht. Die Standardimplementierung
bleibt gemäß Auswahlentscheidung erhalten. Warnungen sind bei der
abschließenden Evaluation zu protokollieren.

Die vereinfachte Priorberechnung wurde auf den 7.848 archivierten
Einzelversuchen mit der früheren Implementierung bei vollständiger
Priorverwendung verglichen. Für die ursprüngliche und die ausgewählte
Priorbreite sowie einen geänderten Referenzfaktor und beide binären
Klassenfälle betrug die maximale absolute Abweichung bei Basisverteilung,
Residualtargets und projizierten Wahrscheinlichkeiten jeweils 0,0.
Bei zwei vorhandenen historischen RF-Artefakten der Merkmalsversionen
v3 und v4 wurden je 128 gespeicherte Eingabezeilen vor und nach der
Änderung ausgewertet. Die Wahrscheinlichkeiten waren bitweise identisch.
Die ursprünglichen Hyperparameter dieser Artefakte bleiben erhalten.
Bereits mit vollständigem Prior trainierte konfigurierbare Artefakte
werden beim Laden kompatibel normalisiert. Für frühere
Explorationsartefakte mit abweichender Physikintegration ist ein
erneutes Training erforderlich. Die historischen Probit- und Logit-Modelle
behalten ihre bisherigen Implementierungen.

Die Bibliotheken der explorativen Auswertung waren Python 3.14.10,
NumPy 2.5.4, SciPy 1.18.1 und scikit-learn 1.9.1. Die tatsächlichen
Bibliotheksversionen werden je Modellartefakt gespeichert und beim Laden
geprüft. Für einen reproduzierbaren finalen Vergleich ist derselbe
Bibliotheksstand bei allen zwölf Fits und der Auswertung zu verwenden.

Die gezielten lokalen Prüfläufe ergaben 35 bestandene Tests in AutoTune
und 107 in Training. Zusätzlich wurden mit einem kleinen synthetischen
Datensatz alle zwölf regulären Standardkonfigurationen testweise trainiert,
gespeichert, geladen und werkstückbasiert kreuzvalidiert. Alle zwölf Abläufe
waren erfolgreich. Ruff meldete in beiden Repositories keine Befunde.
Die Rasterbewertung wurde über die Modelltests geprüft. Der separate
GUI-Test `tests/test_ml_search.py` konnte auf diesem Rechner wegen der
fehlenden TwinCAT-Bibliothek `TcAdsDll.dll` nicht ausgeführt werden.
Die Prüfung des Programmstarts und des betroffenen Ablaufs auf dem
Ziel-IPC steht vor dem produktiven Einsatz an.
