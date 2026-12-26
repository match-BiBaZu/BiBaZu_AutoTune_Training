# Gemeinsame Residualregression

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
P_base     = lambda * P_physical + (1 - lambda) / K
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
| `prior_b` | 1000 mbar | positive Breite des Druckübergangs |
| `prior_c` | 1,0 | positiver Faktor der Referenz innerhalb des Priors |
| `prior_epsilon` | 0,02 | Overflip-Anteil im Dreiklassenprior, 0 bis 1 |
| `prior_weight` | 1,0 | Physikgewicht lambda, 0 bis 1 |

Am Referenzdruck gilt standardmäßig `[0.50, 0.49, 0.01]`.
Lambda 0 setzt eine Gleichverteilung als Basis an. Die physikalisch
abgeleiteten Eingangsmerkmale bleiben dabei erhalten. Der Faktor c wirkt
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
| Beobachtungsvarianz `noise_variance` | 0,1 |
| Numerischer Jitter | 1e-8 |
| GPR `alpha` | 0,10000001 |
| `normalize_y` | False |
| Zufallsstart | 0 |
| Max. Versuche im Trainingsregister | 10.000 |
| `copy_X_train`, `n_targets` | True, None (aus der Zielmatrix bestimmt) |

Der StandardScaler verwendet `copy=True`, `with_mean=True` und `with_std=True`.

Einzelne One-Hot-Ziele sind kategoriale Zufallsbeobachtungen. Ihre bedingte
Varianz für eine Klasse ist `p_k * (1 - p_k)`, bis zu 0,25. Die Kreuzkovarianz
zweier verschiedener Klassen ist `-p_k * p_j`. Eine konstante positive
Varianz von 0,1 approximiert als Startwert dieses heteroskedastische und
korrelierte Beobachtungsrauschen. Der physikalische Dreiklassenprior am
Referenzdruck ergibt im Mittel über die Klassen eine Bernoulli-Varianz
von rund 0,17. In den Sättigungsbereichen ist sie deutlich kleiner.
Der Wert 0,1 liegt zwischen diesen Größenordnungen. Identische Eingänge mit unterschiedlichen
Ausgängen bleiben zulässig. Die regularisierte Kovarianzmatrix
`K + (sigma² + jitter) * I` ist auch bei wiederholten Eingängen positiv definit. Der separate kleine
Jitter hat eine numerische Funktion. Die feste Varianz vermeidet einen
zusätzlichen optimierten WhiteKernel-Parameter und hält den
Rauschannahmenvergleich nachvollziehbar. Sie ist eine Hypothese für die spätere
experimentelle Prüfung.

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
`StandardScaler` und `MLPRegressor`.

| Einstellung | Wert |
|---|---|
| Versteckte Schichten | 32, 16 |
| Versteckte Aktivierung | tanh |
| Ausgabe | 2 bzw. 3 lineare Residualoutputs (identity) |
| Loss | squared_error |
| Solver | lbfgs |
| L2-Regularisierung `alpha` | 10,0 |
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
die Summe der quadrierten Verbindungsgewichte. Die quadratische
Regressions-Loss-Funktion mittelt die Fehlerquadrate über Beobachtungen
und Ausgaben mit Faktor 1/2. In der lokal eingesetzten scikit-learn-Version
1.9.1 summiert die Implementierung der Backpropagation dagegen die Beiträge
der Outputs zu den Gewichtsgradienten und normiert über die Beobachtungen.
Diese Skalierungsdifferenz kann bei Multi-Output und L-BFGS die
Konvergenz beeinflussen. Bei 7.848 Einzelbeobachtungen der bisherigen
Datengrundlage beträgt der Koeffizient des L2-Terms rund 0,000637.
Der Startwert 10 soll bei den auf Wahrscheinlichkeiten begrenzten
Residuen eine moderate Glättung erlauben. Die bisherige Logit-Eigenimplementierung
nutzt `0.03/2` auf ihren Parametervektor, und der direkte MLPClassifier
verwendet einen anderen Loss mit `alpha=300`. Eine direkte Gleichsetzung
dieser Werte wäre daher wissenschaftlich ungeeignet. Die Regularisierung
bleibt als Hyperparameter für den späteren werkstückbasierten Vergleich offen.
In kleineren Trainingsfalten ist der L2-Koeffizient aufgrund der Division
durch die Faltengröße etwas größer.
L-BFGS verwendet die von sklearn bereitgestellte Backpropagation mit
linearem Multi-Output und quadratischem Loss. Bei sehr kleinen synthetischen
Datensätzen können sklearn-Konvergenzwarnungen auftreten. Optimierungsstatus
und Generalisierung sollten in der experimentellen Untersuchung mit betrachtet werden.

### Random Forest

`ResidualRandomForestClassifier` behält seinen bisherigen Modul- und
Klassennamen in `random_forest.py` sowie `forest_` als gespeicherten
Regressor. Das Training verwendet die gemeinsame Residualarchitektur.

| Einstellung | Wert |
|---|---|
| Regressor | RandomForestRegressor (Multi-Output) |
| Anzahl Bäume | 300 |
| Mindestanzahl Versuche je Blatt | 5 |
| Merkmalsanteil je Split | 0,5 |
| Maximale Tiefe | None |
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
Bei den Residual-Regressionsmodellen kommen `physical_prior`, `prior_weight`,
`hyperparameters`, `regressor_hyperparameters` und bei GPR/MLPR
`scaler_hyperparameters` hinzu. Der GPR hält außerdem den tatsächlich
optimierten Kernel in `fitted_kernel` fest. Die skops-Whitelist ist auf die
jeweilige konkrete Modellart und erforderliche Kernel-/Baumtypen begrenzt.

Die Kreuzvalidierung nutzt den gespeicherten Snapshot und klont das gespeicherte
Modell mit seinen Prior- und Regressor-Einstellungen. GroupKFold hält wie bisher
in bis zu fünf Falten vollständige Werkstücke zurück. Der StandardScaler
wird innerhalb jedes Fits ausschließlich auf dessen Trainingsdaten angepasst.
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
Wahrscheinlichkeiten, Projektionseingriffe und der Einfluss von lambda
mit identischen Werkstückfalten zu untersuchen. Bei den Priorvarianten
sollte die Bedeutung des Referenzdruckfaktors c als Veränderung der
Basisverteilung bei identischen ML-Merkmalen dokumentiert werden.
