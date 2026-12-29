# Gemeinsame Residualregression

Die [zwölf regulären Modellkonfigurationen](model_configurations.md) fassen
die finalen Einstellungen nach der explorativen Hyperparameteroptimierung zusammen.

## Modellvergleich

Die regulären zwölf Konfigurationen verwenden dieselben Versuchseinzelbeobachtungen
je Kampagnenauswahl. Die drei Residual-Regressoren verwenden eine gemeinsame
Definition der Physikintegration und eine gemeinsame Wahrscheinlichkeitsrekonstruktion.

| Familie | Reines ML (20) | Semi-PI (26) | Voll-PI (29) | Residual PI (30) |
|---|---|---|---|---|
| Gaussian Process | GPC | GPC | GPC | GPR |
| Neural Network | MLPClassifier | MLPClassifier | MLPClassifier | MLPRegressor |
| Random Forest | RFC | RFC | RFC | RFR |

| Modellkennung | Modell in der Oberfläche |
|---|---|
| `gp_physics_classifier` | Gaußprozess |
| `deep_mlp_classifier` | Neuronales Netzwerk (MLP, 2 Schichten) |
| `random_forest_classifier` | Random Forest |
| `residual_gp_regressor_classifier` | Residual-Gaußprozess (Regression) |
| `residual_mlp_regressor_classifier` | Residual-MLP (Regression) |
| `residual_rf_classifier` | Residual Random Forest |
| `residual_gp_ovr_classifier` | Residual-Gaußprozess (Probit OvR) |
| `residual_mlp_classifier` | Residual-MLP (Logit) |

Die letzten zwei Ansätze sind zusätzliche Residualvarianten. Sie verwenden
weiterhin die bisherigen Funktionen in `gaussian_process.py`, `neural_network.py`
und `prior.py` des AutoTune-Repositories. Die früheren ordinalen und
Vier-Schichten-Modelle behalten ihre bisherige Artefaktkompatibilität.

## Basisverteilung und Regressionsziel

Mit SPS-Druck `p` und analytischem SPS-Referenzdruck `p_ref` der ersten
Kippkante gilt

```text
z          = a * tanh((p - c * p_ref) / b)
P_tip      = Phi(z)
P_physical = [Phi(-z), (1 - epsilon) * P_tip, epsilon * P_tip]
P_base     = P_physical
r_i        = one_hot(y_i) - P_base(x_i)
P_raw      = P_base(x) + regressor.predict(X_residual)
P_final    = projection_onto_probability_simplex(P_raw)
```

K bezeichnet die Zahl beobachteter Klassen. Die Klassenreihenfolge lautet
`not_flipped`, `flipped`, `overflipped`. Bei zwei Klassen entfällt die
unbeobachtete Klasse. Wie beim bisherigen Prior gilt bei
`not_flipped`/`flipped` die Verteilung `[Phi(-z), Phi(z)]`.
Bei `flipped`/`overflipped` liefert die erste Kippkante keine Unterscheidung
der beiden Endzustände, daher gilt `[0.5, 0.5]`.

| Priorparameter | Standardwert | Bedeutung |
|---|---:|---|
| `prior_a` | 2,0 | positive Probit-Skalierung und Sättigungsgrenze |
| `prior_b` | 2000 mbar | positive Breite des Druckübergangs |
| `prior_c` | 1,0 | positiver Faktor der Referenz innerhalb des Priors |
| `prior_epsilon` | 0,02 | Overflip-Anteil im Dreiklassenprior, 0 bis 1 |

Am Referenzdruck gilt standardmäßig `[0.50, 0.49, 0.01]`.
Die physikalische Verteilung dient unmittelbar als Basisverteilung. Der Faktor c wirkt
ausschließlich im Prior, Druckdifferenz und Druckverhältnis verwenden immer
den ursprünglichen analytischen SPS-Referenzdruck.

Die Ausgangswahrscheinlichkeiten werden an jedem einzelnen beobachteten
Versuch berechnet. Beispielsweise ergibt die Beobachtung `flipped` am
Referenzdruck das Ziel `[-0.50, 0.51, -0.01]`. Die Residuen summieren sich
zeilenweise bis auf Rundungsfehler zu null. Aufgrund
`E[one_hot(Y) | x] = P(Y | x)` schätzt die bedingte mittlere Korrektur
die Abweichung von der Basisverteilung. Bei einer Korrektur von null erhält
man die Basis zurück. Positive und negative Korrekturen sind zulässig.

Die euklidische Projektion minimiert `||P - P_raw||²` unter den Bedingungen
`P_k ≥ 0` und `sum(P_k) = 1`. Der bestehende Sortier- und Schwellenalgorithmus
behandelt die gesamte Wahrscheinlichkeitsverteilung gemeinsam. Beispiel
`[-0.10, 0.95, 0.15]` ergibt `[0.00, 0.90, 0.10]`.
So sind auch mehrere getrennte Flipfenster modellierbar.

## Implementierung und Hyperparameter

Die Laufzeitmodelle liegen unter `BiBaZu_AutoTune/src/bibazu_autotune/ml/residual_learning/`.
`probability_regression.py` enthält die gemeinsamen Prior-Standardwerte,
Basisverteilung, Merkmalsselektion, One-Hot-Residuen, Projektion und
`ProbabilityResidualClassifier`. Die Fassaden erben von scikit-learn
`ClassifierMixin` und `BaseEstimator`. Sie stellen `fit`, `predict`,
`predict_proba`, `classes_`, `n_features_in_`, `get_params`, `set_params`
und `clone` bereit. Der Prior wird beim Fit festgehalten und bei der
Vorhersage wiederverwendet.

Aktuell verwendet `residual-fill-2x2x2-axis-v4` 30 Merkmale. Die gemeinsame
Korrektur entfernt den analytischen Überdruck und den SPS-Referenzdruck mittels
der bisherigen Residual-Merkmalsselektion. Daraus ergeben sich 28 Eingaben.
Sie übernimmt die aktuellen korrigierten STL-Füllgrade und alle relativen
Druckmerkmale. Für alte Residualschemas ohne relative Druckmerkmale wird
die bisherige RF-Ableitung aus dem ursprünglichen Referenzdruck wiederverwendet.

### Gaussian Process

`ResidualGaussianProcessRegressorClassifier` in `probability_regression.py`
verwendet `StandardScaler` und einen `GaussianProcessRegressor`.

| Einstellung | Wert |
|---|---|
| Kernel | ConstantKernel × isotroper RBF |
| ConstantKernel Anfangswert, Grenzen | 1,0 / 0,01–100 |
| RBF-Längenskala Anfangswert, Grenzen | 1,0 / 0,01–100 |
| Optimierer | L-BFGS-B (`fmin_l_bfgs_b`) |
| Neustarts | 0 |
| Beobachtungsvarianz `noise_variance` | 5,0 |
| Numerischer Jitter | 1e-8 |
| GPR `alpha` | 5,00000001 |
| `normalize_y` | False |
| Zufallsstart | 0 |
| Max. Versuche im Trainingsregister | 10.000 |
| `copy_X_train`, `n_targets` | True, None (aus der Zielmatrix bestimmt) |

Der StandardScaler verwendet `copy=True`, `with_mean=True` und `with_std=True`.

Einzelne One-Hot-Ziele sind kategoriale Zufallsbeobachtungen. Ihre bedingte
Varianz für eine Klasse ist `p_k * (1 - p_k)`, bis zu 0,25. Die Kreuzkovarianz
zweier verschiedener Klassen ist `-p_k * p_j`. Der ursprüngliche Startwert 0,1
orientierte sich an dieser Varianz. Die explorative Hyperparameteroptimierung
empfiehlt 5,0 als effektive Regularisierung der GP-Kovarianz. Der Wert geht
über die mögliche Bernoulli-Varianz hinaus und beschreibt hier die Stärke
der Glättung. Identische Eingänge mit unterschiedlichen
Ausgängen bleiben zulässig. Die regularisierte Kovarianzmatrix
`K + (sigma² + jitter) * I` ist auch bei wiederholten Eingängen positiv definit. Der separate kleine
Jitter hat eine numerische Funktion. Die feste Varianz vermeidet einen
zusätzlichen optimierten WhiteKernel-Parameter und hält den
Rauschannahmenvergleich nachvollziehbar.

Alle Klassenresiduen bilden eine Matrix mit zwei oder drei Spalten. sklearn
verwendet einen gemeinsamen Kernel und eine gemeinsame Cholesky-Faktorisierung
für die Ausgabespalten. Die marginalen Log-Likelihoods werden für die
Kerneloptimierung summiert. Das Modell nimmt dabei bedingt unabhängige
gaußsche Outputs mit gemeinsamer Kovarianz an. Die tatsächliche
Klassenkorrelation wird dadurch approximiert. Der gemeinsame lineare
Posterior-Mittelwert erhält die Nullsummenstruktur der Trainingsziele bis auf
Rundungsfehler. `normalize_y=False` sorgt für den Nullmittelwert außerhalb
des Trainingsbereichs. Dort verschwindet die RBF-Kovarianz zu den
Trainingspunkten und die Vorhersage geht zur Basisverteilung zurück.
Für Klassenwahrscheinlichkeiten wird ausschließlich der Residualmittelwert
verwendet.

Die exakte dichte GP-Regression benötigt quadratischen Speicher und kubische
Faktorisierungszeit in der Beobachtungszahl. sklearn legt während der
Gradientenberechnung auch Matrizen mit einer zusätzlichen Outputdimension an.
Der gemeinsame Kernel spart wiederholte Faktorisierungen, während der
Spitzenbedarf bei mehreren Outputs weiterhin erheblich sein kann. Das
Trainingsregister nutzt die bestehende GP-Größenbeschränkung, BLAS-Aufteilung
und Optimierungsfortschrittsanzeige. Bei großen parallelen GP-Läufen sollte
vorab der verfügbare RAM auf dem Trainingsrechner berücksichtigt werden.

### Neural Network

`ResidualMLPRegressorClassifier` in `probability_regression.py` verwendet
`StandardScaler` und den unveränderten `sklearn.neural_network.MLPRegressor`.

| Einstellung | Wert |
|---|---|
| Versteckte Schichten | 64, 32 |
| Versteckte Aktivierung | tanh |
| Ausgabe | 2 bzw. 3 lineare Residualoutputs (identity) |
| Loss | squared_error |
| Solver | lbfgs |
| L2-Regularisierung `alpha` | 300,0 |
| Max. Iterationen | 2000 |
| `max_fun`, `tol` | 15000, 0,0001 |
| Zufallsstart | 0 |
| `warm_start`, `verbose`, `early_stopping` | False, False, False |

Der StandardScaler verwendet dieselben Einstellungen wie beim GPR.
Die weiteren sklearn-Standardparameter für stochastische Solver
(`batch_size="auto"`, `learning_rate="constant"`, `learning_rate_init=0.001`,
`power_t=0.5`, `shuffle=True`, `momentum=0.9`, `nesterovs_momentum=True`,
`validation_fraction=0.1`, `beta_1=0.9`, `beta_2=0.999`, `epsilon=1e-8`,
`n_iter_no_change=10`) sind für den gewählten L-BFGS-Solver ohne Einfluss.

scikit-learn skaliert den L2-Term mit `alpha/(2*n_samples)` bezogen auf
die Summe der quadrierten Verbindungsgewichte. Bei 7.848 Einzelbeobachtungen
der bisherigen Datengrundlage beträgt der Koeffizient des L2-Terms bei
`alpha=300` rund 0,0191. Dieser Wert wurde im explorativen
werkstückbasierten Vergleich ausgewählt. Die historische Logit-Eigenimplementierung
nutzt `0.03/2` auf ihren Parametervektor. Der direkte MLPClassifier
verwendet einen anderen Loss und im finalen Standardprofil `alpha=300`. Die jeweilige
Zielfunktion bestimmt die Bedeutung der Regularisierungsparameter.
In kleineren Trainingsfalten ist der L2-Koeffizient aufgrund der Division
durch die Faltengröße etwas größer.

#### Befund zur Multi-Output-Gradientenskalierung

Am 26.12.2026 wurden Verlust und Gradient in der lokal eingesetzten
scikit-learn-Version 1.9.1 anhand des Bibliotheksquellcodes und einer
numerischen Gradientenprüfung untersucht.

Seien $N$ die Anzahl der Trainingsbeobachtungen, $K$ die Anzahl der beobachteten
Klassen bzw. Residualoutputs, $\hat r_{ik}$ die vorhergesagte Residualkorrektur
und $r_{ik}$ das Regressionsziel. Mit den Gewichtsmatrizen $W_l$ und den
Biasvektoren $b_l$ ergibt sich der von sklearn ausgewertete quadratische Loss
für ungewichtete Beobachtungen aus

$$
L(W,b)=L_{\mathrm{data}}+L_{\mathrm{L2}},
\qquad
L_{\mathrm{data}}=\frac{1}{2 N K}\sum_{i=1}^{N}\sum_{k=1}^{K}(\hat r_{ik}-r_{ik})^2,
\qquad
L_{\mathrm{L2}}=\frac{\alpha}{2N}\sum_l\|W_l\|_F^2.
$$

`squared_loss` in `sklearn/neural_network/_base.py` mittelt den quadratischen
Fehler über Beobachtungen und Outputs. In
`sklearn/neural_network/_multilayer_perceptron.py` bildet `_backprop`
dagegen das Ausgabedelta aus der direkten Differenz von Vorhersage und Ziel.
`_compute_loss_grad` dividiert die daraus berechneten Gewichts- und Biasgradienten
durch die Beobachtungszahl, wobei der L2-Gradient der Verbindungsgewichte
gesondert hinzukommt. Die Division des Datenanteils durch $K$ fehlt.
Mit $\theta=(W,b)$ gilt damit für den an L-BFGS übergebenen Gradienten

$$
g_{\mathrm{sklearn}}=
K\,\nabla_{\theta}L_{\mathrm{data}}+
\nabla_{\theta}L_{\mathrm{L2}}.
$$

Die vom Optimierer ausgewertete Loss-Funktion und der Gradientenvektor sind
somit bei $K>1$ inkonsistent. Der L2-Anteil ist korrekt skaliert. Bei drei
Outputs ist der Datenanteil dreifach skaliert, was relativ zum Datenanteil
einer schwächeren Regularisierung entspricht. L-BFGS erhält damit eine
Loss-Funktion und ein Gradientenfeld aus unterschiedlich gewichteten
Zielfunktionen. Eine Änderung von `alpha` beeinflusst das Verhältnis der
Daten- und Regularisierungsanteile, während die Inkonsistenz der Berechnung
erhalten bleibt.

Für den numerischen Vergleich wurden neun synthetische Beobachtungen mit
drei Eingangsmerkmalen, drei One-Hot-Residualzielen (abzüglich
`[0.50, 0.49, 0.01]`), zwei versteckten Schichten mit vier und drei Neuronen,
Tanh, L-BFGS, `alpha=0.7` und `random_state=0` verwendet. Die Eingaben wurden
mit NumPy-Zufallsstart 42 erzeugt. Nach einem Initialisierungslauf mit einer
Iteration wurde der Gradient aller 43 Parameter durch zentrale finite
Differenzen mit Schrittweite `1e-6` geprüft. Der separat berechnete
temporäre Korrekturgradient lautet

$$
g_{\mathrm{korr}}=
\frac{g_{\mathrm{sklearn}}-\nabla_{\theta}L_{\mathrm{L2}}}{K}
+\nabla_{\theta}L_{\mathrm{L2}}.
$$

| Gradient | Maximaler Absolutfehler gegenüber finiten Differenzen | Euklidische Fehlernorm |
|---|---:|---:|
| Nativer sklearn-Gradient | 0,2372107 | 0,4678166 |
| Temporär korrigierter Gradient | 3,99 × 10⁻¹¹ | 1,31 × 10⁻¹⁰ |

Nach Abzug des L2-Anteils betrug das Verhältnis der Norm des nativen
Datengradienten zur Norm des numerischen Datengradienten 3,0000000001.
Damit ist die Skalierungsinkonsistenz für die geprüfte Bibliotheksversion
numerisch bestätigt.

#### Temporärer werkstückbasierter Vergleich

Am 26.12.2026 wurden der native MLPRegressor und eine ausschließlich im
Arbeitsspeicher gradientenkorrigierte Vergleichsvariante jeweils mit
`alpha=1`, `alpha=10` und `alpha=30` getestet. Für die Vergleichsvariante
wurde der Datenanteil der Gradienten je Schicht durch die Anzahl der
Ausgaben geteilt. Die native L2-Regularisierung blieb bei demselben
Alpha-Wert erhalten. Der Versuch umfasste 30 Fits.

Verwendet wurde der korrigierte Datensatz der historischen Batch-Auswertung
vom 26.12.2026 (archiviert unter `D:/Studienarbeit/Archiv_BiBaZu_AutoTune/model_runs/2026-12-26/dataset.pkl`) mit 7.848
Einzelversuchen an 10 Werkstücken und Merkmalsversion `residual-fill-2x2x2-axis-v4`
(30 Merkmale, 28 Regressoreingaben). Die fünf gespeicherten Testwerkstückgruppen
wurden exakt reproduziert.

| Falte | Trainingsversuche | Testversuche | Testwerkstücke |
|---:|---:|---:|---:|
| 1 | 5680 | 2168 | 1 |
| 2 | 6458 | 1390 | 1 |
| 3 | 6305 | 1543 | 2 |
| 4 | 6515 | 1333 | 2 |
| 5 | 6434 | 1414 | 4 |

Alle damaligen Varianten verwendeten die ursprünglichen Priorparameter (b=1000 mbar), dieselben Residualziele,
denselben faltenweise trainierten StandardScaler, zwei versteckte Schichten
mit 32 und 16 Neuronen, Tanh, L-BFGS, `max_iter=2000`, `max_fun=15000`,
`tol=1e-4` und `random_state=0`. Die Vorhersagen wurden wie im regulären
Residualmodell auf den Wahrscheinlichkeitssimplex projiziert.
Die Kennzahlen wurden über sämtliche Out-of-Fold-Vorhersagen berechnet.
Der Multiclass-Brier entspricht dem Mittelwert über Beobachtungen der
Summe der quadrierten Klassenwahrscheinlichkeitsfehler.

| Variante | Alpha | Brier flipped ↓ | Multiclass-Brier ↓ | Log Loss ↓ | Accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| sklearn | 1 | 0,207391 | 0,510289 | 4,593260 | 66,28 % |
| Temporär korrigiert | 1 | 0,201537 | 0,534941 | 4,609503 | 65,53 % |
| sklearn | 10 | 0,184539 | 0,479146 | 2,344834 | 64,35 % |
| Temporär korrigiert | 10 | 0,177900 | 0,494025 | 2,495832 | 65,06 % |
| sklearn | 30 | 0,183143 | 0,508717 | 2,492889 | 63,24 % |
| Temporär korrigiert | 30 | 0,172086 | 0,493752 | 2,087089 | 65,14 % |

| Variante | Alpha | Iterationen je Falte | Ø Iterationen | Konvergenzwarnungen | Trainingsdauer gesamt (s) | CPU-Zeit gesamt (s) |
|---|---:|---|---:|---:|---:|---:|
| sklearn | 1 | 552, 697, 745, 488, 857 | 667,8 | 0 | 33,01 | 32,02 |
| Temporär korrigiert | 1 | 412, 847, 650, 616, 560 | 617,0 | 0 | 33,36 | 31,02 |
| sklearn | 10 | 324, 393, 197, 204, 379 | 299,4 | 0 | 16,79 | 16,41 |
| Temporär korrigiert | 10 | 328, 299, 261, 507, 228 | 324,6 | 0 | 16,63 | 16,00 |
| sklearn | 30 | 194, 247, 130, 136, 106 | 162,6 | 0 | 14,54 | 14,36 |
| Temporär korrigiert | 30 | 229, 206, 152, 202, 159 | 189,6 | 0 | 9,07 | 8,97 |

Die Trainingsdauer umfasst jeweils Standardisierung und Fit über alle fünf
Falten. Die Läufe wurden auf einem BLAS-Thread mit der Windows-Prozesspriorität
`Below Normal` ausgeführt, während der historische Batch weiterlief.
Die gemessenen Wandzeiten sind daher als Werte dieser konkreten Ausführung
zu interpretieren.

Die temporär korrigierte Variante mit Alpha 30 erreichte den niedrigsten
Flip-Brier-Score und Log Loss. Der native MLPRegressor mit Alpha 10
erreichte den niedrigsten Multiclass-Brier und mit Alpha 1 die höchste
Accuracy. Diese Ergebnisse zeigen auch, dass eine mathematisch konsistente
Gradientenberechnung allein keine durchgehend besseren Testmetriken
garantiert. Alle 30 Fits wurden ohne Konvergenzwarnung abgeschlossen.
Der numerische Gradientenvergleich liefert davon unabhängig den Nachweis
der Skalierungsinkonsistenz.

**Implementierungsentscheidung.** Für die Studienarbeit bleibt der unveränderte
Standard-MLPRegressor von scikit-learn erhalten. Die spätere
Hyperparameteruntersuchung ergab `alpha=300` und Schichtgrößen (64, 32).
Damit folgt die Regressionsimplementierung einer etablierten Bibliotheksklasse.
Die Gradientenkorrektur wurde ausschließlich für den temporären Vergleich
verwendet. Der Vergleich dient der Einordnung der festgestellten
versionsspezifischen Inkonsistenz. Die finalen Hyperparameter und die beobachteten
L-BFGS-Warnungen sind in [den Modellkonfigurationen](model_configurations.md)
dokumentiert. Bei der wissenschaftlichen
Interpretation sind der übergebene Loss, das davon abweichende
Gradientenfeld sowie die empirischen Validierungsmetriken zu unterscheiden.
Die verwendete scikit-learn-Version wird gemeinsam mit den Modellen gespeichert.
Der temporäre Versuch wurde ausschließlich im Arbeitsspeicher ausgeführt.
Die Tabelle dokumentiert eine explorative Diagnose der Gradientenberechnung.

### Random Forest

`ResidualRandomForestClassifier` behält seinen bisherigen Modul- und
Klassennamen in `random_forest.py` sowie `forest_` als gespeicherten
Regressor. Das Training verwendet die gemeinsame Residualarchitektur.

| Einstellung | Wert |
|---|---|
| Regressor | RandomForestRegressor (Multi-Output) |
| Anzahl Bäume | 150 |
| Mindestanzahl Versuche je Blatt | 40 |
| Merkmalsauswahl je Split | sqrt |
| Maximale Tiefe | 20 |
| Kriterium | squared_error |
| Bootstrap | True |
| Zufallsstart | 0 |
| n_jobs | 1 |
| Standardisierung | entfällt |
| `min_samples_split`, `min_weight_fraction_leaf` | 2, 0 |
| `max_leaf_nodes`, `max_samples` | None, None |
| `min_impurity_decrease`, `ccp_alpha` | 0, 0 |
| `monotonic_cst` | None |
| `oob_score`, `warm_start`, `verbose` | False, False, 0 |

Mit dem bisherigen Prior und den bisherigen RF-Einstellungen entstehen
dieselben Residualtargets, Bäume und Wahrscheinlichkeiten innerhalb
numerischer Genauigkeit. Alte RF-Dateien erhalten bei fehlenden
Konfigurationsattributen ihre fest definierten historischen Werte.

## Training, Speicherung und Validierung

Die Training-Fabriken liegen in `bibazu_autotune_training/residual_learning/__init__.py`,
die Registrierung in `training_registry.py`. Die Hyperparameter können beim
Erzeugen eines Modells per Keyword-Argument oder vor dem Fit per
`set_params` geändert werden. Standardwerte der Priorparameter liegen zentral
in `probability_regression.py`. Neue Priorwerte betreffen neu trainierte Modelle.
Nach einer Parameteränderung an einem bereits trainierten Schätzer ist ein
erneuter Fit zum Speichern erforderlich. Die Vorhersage verwendet weiterhin
den zuvor trainierten Prior, solange das Modell noch nicht erneut angepasst wurde.

Die bestehenden skops-Modellbundles enthalten Modellart, Modellansatz,
Merkmalsversion, Klassen, Bibliotheken, Trainingsdauer und Trainingssnapshot.
Bei den Residual-Regressionsmodellen kommen `physical_prior`,
`hyperparameters`, `regressor_hyperparameters` und bei GPR/MLPR
`scaler_hyperparameters` hinzu. Der GPR hält außerdem den tatsächlich
optimierten Kernel in `fitted_kernel` fest. Die skops-Whitelist ist auf die
jeweilige konkrete Modellart und erforderliche Kernel-/Baumtypen begrenzt.
Gespeicherte Residual-Regressionsmodelle, die mit dem früheren Physikgewicht 1
trainiert wurden, werden beim Laden auf die direkte Prior-Berechnung abgebildet.
Modelle mit abweichenden Gewichten erfordern ein erneutes Training.

Die Kreuzvalidierung nutzt den gespeicherten Snapshot und erstellt für alle
Modellkonfigurationen ungefitte Klone des gespeicherten Klassifikators.
Die Konstruktorparameter der direkten Modelle einschließlich GPC sowie der
historischen Probit-, Logit- und ordinalen Modelle stammen aus dem Modellartefakt.
Beim Residual-Probit-GP sind die initialen Kernel- und Optimierungswerte
weiterhin fest in dessen Implementierung definiert. Bei den Residual-Regressionsmodellen
werden zusätzlich der gespeicherte innere Regressor und gegebenenfalls der
StandardScaler als ungefitte Vorlagen geklont.

Für GPC und GPR enthält der Klon den initialen Kernel (`kernel`). Die
auf dem Gesamtdatensatz optimierten Kernel (`kernel_`), GP-Faktorisierungen,
Netzgewichte, Bäume und Skalierungsstatistiken werden in jeder Falte neu
bestimmt. GroupKFold hält wie bisher in bis zu fünf Falten vollständige
Werkstücke zurück. Der StandardScaler wird innerhalb jedes Fits ausschließlich
auf dessen Trainingsdaten angepasst. Bei optionalen Referenzvergleichen wird
der Referenzklassifikator mit den dafür vorgesehenen Standardeinstellungen
trainiert. Der GPC-Cache berücksichtigt neben dem Trainingssnapshot auch die
Konfiguration der ungefitten Vorlage.
Die externe Prüfung wertet die bereits trainierten Modelle an neuen Werkstücken
aus. Log Loss, Flip-Brier-Score, Konfusionsmatrix und Aufschlüsselung nach
Werkstück und Zielwinkel werden einheitlich berechnet. Die
`simplex_projection`-Diagnose enthält den Anteil der Korrekturen mit Distanz
größer als 1e-12 sowie die mittlere und maximale euklidische Distanz zur
unprojizierten Vorhersage.

Die Modellwahl in AutoTune verwendet die registrierte Merkmalsversion und
`predict_proba`. Die Rastersuche und ihre Bewertung mit 90 % Flipwahrscheinlichkeit,
8 % Nachbarwahrscheinlichkeit, je 1 % Druck- und Impulsdauerpräferenz
verwenden den bisherigen Ablauf.

Für den späteren experimentellen Vergleich sind insbesondere die feste
GP-Rauschannahme, MLP-Regularisierung, mögliche Kalibrierung der
Wahrscheinlichkeiten und Projektionseingriffe
mit identischen Werkstückfalten zu untersuchen. Bei den Priorvarianten
sollte die Bedeutung des Referenzdruckfaktors c als Veränderung der
Basisverteilung bei identischen ML-Merkmalen dokumentiert werden.
