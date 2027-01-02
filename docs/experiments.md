# Experimentelle Datenerfassung und Trainingsdaten

`Start.cmd` startet die separate PyQt6-GUI in
`BiBaZu_AutoTune_Training`. Die normale AutoTune-Anwendung wird weiterhin aus
`BiBaZu_AutoTune/Start.cmd` gestartet. Gemeinsame Modell-, Geometrie- und
SPS-Komponenten werden als installierte Abhängigkeit aus AutoTune verwendet.

```powershell
./Start.cmd
./Start.cmd --demo
# Alternativ nach erneutem Setup / Installation:
uv run bibazu-autotune-training
```

Nach dem Update einmal `Setup.ps1` ausführen; OpenCV wird nun auch für die
Videoauswertung der Trainings-GUI benötigt. Der normale Start
verwendet dieselbe exklusive SPS-API und denselben Prozess-Lock wie AutoTune.
AutoTune, Pressure Control und Drucktest vorher schließen. Öffnen und Verbinden
starten weder das Band noch einen Versuch. Bei Sitzungsende oder Verbindungsfehler
greift der vorhandene SPS-Dienst mit seinem Bandstopp ein.

CLI-Optionen: `--pressure-url`, `--vision-url`, `--plc-ip`, `--ams-net-id`,
`--ads-port`, `--output-dir`, `--demo`. Die Simulation verbindet keine Hardware
und benötigt keine laufende Kamera-GUI; ihre Kampagnen sind als simuliert markiert.
Eine Demo-Kamera wird für eine reale SPS-Messkampagne abgelehnt.
Reale Messkampagnen benötigen die **Trainingsimpuls-Erweiterung Version 1** im
TwinCAT-Programm und einen aktualisierten AutoTune-SPS-Dienst.

Die Repositories liegen im Workspace nebeneinander. `Setup.ps1` richtet eine
eigene virtuelle Umgebung ein und installiert AutoTune als lokale, editierbare
Abhängigkeit. Die Trainings-GUI startet ihren SPS-Dienst weiterhin selbst;
`--pressure-url` wählt alternativ einen bereits gestarteten Dienst. Kamera-API,
SPS-Sitzungen und die gemeinsame Prozesssperre bleiben unverändert.
Neue Kampagnen liegen standardmäßig in `BiBaZu_AutoTune_Training/data/experiments`.
Bestehende Kampagnen unter `BiBaZu_AutoTune/data/experiments` bleiben dort und
können über die Ordnerauswahl geöffnet oder wiederaufgenommen werden.

## 1. Bauteil, Kandidat und Raster vorbereiten

Über **Standardordner …** neben den Ladebuttons lassen sich getrennte Startordner
für Roadmap und STL festlegen. Sie bleiben für den nächsten Programmstart
gespeichert und gelten auch für **STL zuordnen**. Leere Felder setzen die jeweilige
Vorgabe zurück. Ist ein gespeicherter Ordner nicht erreichbar, verwendet die
Dateiauswahl den bisherigen Standardordner.

1. Unter **Versuche aufnehmen → Bauteil und Raster** eine Roadmap auswählen,
   oder eine STL laden und im bestehenden Pose-Dialog Ausgangs-/Zielpose festlegen.
   Eine fehlende Roadmap-STL kann über **STL zuordnen** ergänzt werden.
2. Unter **Modell und Geometrie** Dichte, Montage und Modellparameter prüfen.
   Die gespeicherten AutoTune-Modellstandards stehen auch hier zur Verfügung.
3. Unter **Ausgangswerte (lokal)** Bandgeschwindigkeit, Impulsdauer und
   Verzögerung festlegen. Diese Eingaben übertragen keine SPS-Werte.
4. **Berechnung durchführen**, Kandidaten auswählen und **Kandidat als realen
   Aufbau festlegen** bedienen. Array, aktive Düsen und Offset bleiben während
   der Kampagne fest; andere Arrays sind im Versuch deaktiviert. Änderungen an
   der Vorbereitung erfordern eine erneute Kandidatenwahl.
5. Auf derselben ersten Seite Druck und Impulsdauer jeweils mit
   Minimum, Maximum und Schrittweite festlegen. Ein einzelner Wert ist ebenfalls
   möglich. Der Endwert muss mit der Schrittweite erreichbar sein.

Neben der Bauteil- und Kandidatenauswahl liegen Raster, Wiederholungszahl und
Ablaufvorschau. Nach **Kandidat als realen Aufbau festlegen** zeigt die Tabelle
für jede Impulsdauer des Rasters den **analytischen Überdruck [mbar]** und den
**skalierten SPS-Sollwert [mbar]**. Die Tabelle aktualisiert sich beim Ändern des
Impulsrasters. So lässt sich der SPS-Druckbereich direkt anhand der Sollwerte
festlegen. Modellwarnungen und Werte außerhalb der SPS-Grenzen stehen in der
Spalte **Hinweise**. Bei Änderungen an Bauteil oder Modell werden alte Werte
ausgeblendet, bis erneut ein berechneter Kandidat festgelegt wurde.

Neue Kampagnen nehmen bei einem Druck alle Impulsdauern auf, bevor der Druck
steigt. Die Impulsdauern laufen im ersten Druckblock aufsteigend, im nächsten
absteigend. Zwischen zwei Kombinationen ändert sich damit jeweils eine der
beiden Versuchsgrößen. Die Vorschau zeigt die Reihenfolge und die Anzahl der
Kombinationen und Versuche. Gespeicherte Kampagnen behalten ihre Rasterreihenfolge.

Vorgaben: fünf Wiederholungen, 100 mbar Druckschritt, 10 ms Dauerschritt,
zwei Sekunden Einschwingzeit, 60 Sekunden Aufnahmezeitlimit. Alle sind einstellbar.
Ein noch mit 0/0 belegter Druckbereich wird bei Kandidatenübernahme mit dessen
SPS-Sollwert vorbelegt. Bereits eingestellte Druck- und Impulsbereiche bleiben
erhalten. Zulässig sind 0–6000 mbar und 1–500 ms. Der Druck ist der SPS-Sollwert,
kein sensorisch gemessener Luftdruck.

## 2. Kamera einrichten und aufnehmen

Die bestehende Baumer-Kamera-GUI starten und die echte Kamera verbinden. Dort
Messbereich, Hintergrund, Rutschenreferenz und Nullpunkt für das Bauteil in der
Ausgangslage einrichten. Die Aufnahme muss zunächst beendet und entschärft sein.
Die API läuft normalerweise unter `http://127.0.0.1:8766`.

Den Messbereich so wählen, dass Ausgangslage, vollständige Flipbewegung und eine
stabile Endlage sichtbar bleiben. Die Kamera misst eine 2D-Achse modulo 180°.
Unter **Kameradrehsinn** übernimmt die Automatik das Vorzeichen des gewählten
Drehkommandos aus der Roadmap oder der manuell eingestellten Transition.
Bei umgekehrter Kameraansicht **Vorzeichen umkehren** wählen. Die App merkt sich
diese Automatikvariante. Für einzelne Kampagnen kann das Vorzeichen manuell
vorgegeben werden. Die Vorschau zeigt den Kameradrehsinn vor dem Anlegen an.
Erst nach Prüfung die Beobachtbarkeit bestätigen. Ohne diese Bestätigung werden
Aufnahmen gespeichert und zur Prüfung markiert.

Bei halber Verarbeitungsauflösung den Messbereich möglichst mit gerader Breite
und Höhe in Pixeln einstellen. So lassen sich beide Abmessungen exakt halbieren.
Bei einem 20 × 20 × 30 mm großen Quader lag der Median der Messrate mit einem
Messbereich von 1552 × 820 Pixeln und 100 FPS Sollwert bei rund 100 Bildern pro
Sekunde. 376 von 380 gespeicherten Aufnahmen hatten keine Frame-ID-Lücken.
Die erreichte Rate am eigenen Aufbau während eines Durchlaufs in der Kamera-GUI
unter **Protokoll & Details** anhand von **Messrate** und **ID-Lücken** prüfen.

1. **SPS und Kamera verbinden**. Aktuelle Werte werden gelesen; es entsteht
   noch kein Kampagnenordner.
2. Den realen Aufbau und das Raster bestätigen, den Ausgabeordner wählen und
   **Kampagne anlegen**. Die Versuchsarrays werden deaktiviert.
3. Unter **Durchführung → Reihe starten** die erste Kombination freigeben.
   Standardmäßig braucht jede Kombination eine Freigabe. Auf der Durchführungsseite
   geht das auch per **Leertaste**. Dort startet **Reihen automatisch freigeben**
   die erste und alle folgenden Reihen automatisch. Der Kampagnenzähler zeigt
   die erledigten und geplanten regulären Versuche an, zum Beispiel `55/150`.
4. Die Parameter werden übertragen und zurückgelesen. Beim Start, nach einer
   Pause oder Wiederaufnahme und bei einem Druckwechsel wird die eingestellte
   Druck-Einschwingzeit abgewartet. **BEREIT** erscheint, sobald die Kamera
   scharf ist und die SPS einen einzelnen Impuls für diesen Versuch freigegeben hat.
5. Das Band ausdrücklich über **Band starten** bedienen und das Bauteil in
   Ausgangslage zuführen. Die nächste Aufnahme derselben Kombination wird
   automatisch vorbereitet. Die manuelle Rückführung richtet das Bauteil jedes
   Mal wieder in der Ausgangspose aus.

Neue Kampagnen verwenden unter **Kamera und Kampagne → Durchlauferkennung**
standardmäßig **Bauteil im Bild · ohne Hardwaretrigger**. Die Kamera zeichnet
damit auch Durchläufe ohne Drehbewegung auf. Ein bestätigtes Bauteil startet die
Aufnahme. Sie endet nach der Ruhezeit bei freiem Messbereich oder unmittelbar
vor einem eindeutigen Positionssprung vom Auslauf zum Einlauf. Die aktuelle
Kamera-GUI muss diese API-Erweiterung unterstützen und nach einem Update neu
gestartet werden. Ist beim Scharfschalten bereits ein Bauteil sichtbar, wartet
die Kamera auf mindestens 50 ms freies Bild.

Die SPS verbraucht die Freigabe mit dem ersten gültigen Durchlauf an den
Lichtschranken des ausgewählten Arrays. Pro Aufnahme ist damit höchstens ein
Druckimpuls möglich. Jeden Durchlauf erst bei **BEREIT** und freiem Messbereich
zuführen. Das gilt auch bei Wiederholungen derselben Kombination. Für diesen
Ablauf beginnt jede Aufnahme mit einer eigenen Freigabe und eigenem Vorlauf.
Bestätigt die SPS keinen vollständigen Druckimpuls, bleibt die Aufnahme zur
Prüfung erhalten und wird zur Wiederholung vorgemerkt.

Mit aktueller Kamera-GUI kann die nächste reguläre Wiederholung derselben
Kombination bereits beginnen, während das vorige Prüfvideo geschrieben und
geprüft wird. Die Kamera nutzt den gemeinsamen Bildpuffer und hält dabei
Speicher für den nächsten Vorlauf und eine halbe Sekunde zusätzliche Bilder
frei. Die Freigabe wartet auf einen freien Messbereich. **BEREIT** wartet
zusätzlich auf die neue SPS-Freigabe. Die vorherige Kamera-Konfiguration wird
wiederhergestellt, sobald die letzten Aufnahmen abgeschlossen sind. Bei älterer
Kamera-GUI erfolgt die Freigabe nach dem Speichern.

**Bauteilbestätigung** verlangt bei neuen Kampagnen standardmäßig 100 ms
(einstellbar 50–500 ms) mit mindestens drei aufeinanderfolgenden, gültigen Bildern:
vollständig sichtbare Kontur und Bounding Box, gültiger Winkel, Qualitätswert
mindestens 0,2, höchstens 5° Winkelspanne sowie Konturfläche und Boxseiten innerhalb
±25 % des ersten Kandidatenbilds. Die Position darf sich mit dem Band bewegen.
Ungültige Bilder oder Zeitlücken über 50 ms setzen die Bestätigung zurück.
Kurze Handeingriffe lassen den Versuchsplatz scharf und erzeugen keinen Clip.
Der Vorlaufpuffer umfasst mindestens Bestätigungsdauer plus 50 ms, damit die
Ausgangspose erhalten bleibt. Eine länger passende sichtbare Hand wird dadurch
nicht sicher als Hand erkannt; es gibt keinen STL-Bildabgleich.

Alternativ gilt **Startmodus der Kamera-GUI verwenden**. Bewegungs- oder
Hardwaretrigger werden dann in der Kamera-GUI eingestellt. Im
manuellen Kameramodus ist zusätzlich **Manueller Kameratrigger** verfügbar.
Der ursprüngliche Kamera-/Messstand ist in der Kampagne gespeichert. Beim
Wiederaufnehmen zeigt ein Dialog abweichende Kameraeinstellungen. Wenn Bauteil,
Perspektive und Drehsinn weiterhin passen, lässt sich die Kampagne mit der
aktuellen Einstellung fortsetzen. Diese Einstellung wird je Versuch gespeichert.
Livewerte dienen der Anzeige, die Klassifizierung verwendet die vollständige
gespeicherte Aufnahme.

Zwischen Kombinationen und bei Fehlerpausen sind die Arrays aus. Das Band bleibt
im normalen Ablauf separat bedienbar, auch am Kampagnenende. **Pause / Aufnahme
abbrechen** beendet die laufende Aufnahme und erhält ihre Daten. **Band stoppen**
fordert über eine separate HTTP-Verbindung einen priorisierten SPS-Stopp an und
pausiert die Versuche. Fenster schließen beendet Aufnahme und Sitzung.

## 3. Klassen und Messqualität

Auf der **Durchführungsseite** stehen Ausgangs- und Zielpose direkt über den
Versuchsaktionen. Bei laufenden und wiederaufgenommenen Kampagnen werden dafür
die archivierte STL und die gespeicherten Kampagnenposen verwendet.

**Kampagne abbrechen / löschen** pausiert zuerst den Versuch. Im Dialog kann man
die Kampagne mit erhaltenen Daten abbrechen, nach Abschluss der Aufnahme und
Archivierung ihren gesamten Kampagnenordner löschen oder nur pausieren.
Beim endgültigen Abbruch wird die Sitzung beendet und der SPS-Bandstopp angefordert.
Der Dialog nennt den genauen Datenordner; die Vorgabe erhält die Daten.
Originalaufnahmen im Kamera-Repo und andere Kampagnen werden nicht gelöscht.
Zum Löschen muss der Ordnername mit dem in `campaign.json` gespeicherten Namen
übereinstimmen. Bei älteren Kampagnen dient die UUID als Ordnername.
Verknüpfungen innerhalb eines Ordners verhindern das Löschen.

Die Klassifizierung orientiert sich an der erreichten Enddrehung, nicht am
größten Zwischenwinkel. Bei zunächst ±10° Toleranz gilt:

| Ergebnis | Bedeutung |
| --- | --- |
| `not_flipped` | Enddrehung unter dem Zielband, auch nach Zurückfallen |
| `flipped` | Enddrehung innerhalb des Zielbands einschließlich Grenzen |
| `overflipped` | Enddrehung oberhalb des Zielbands |
| Zu prüfen | Keine ausreichend sichere automatische Entscheidung |

Die **Maximaldrehung** ist der Betrag der größten gemessenen Auslenkung von der
Ausgangslage in beiden Richtungen. Enddrehung und Überschwingen beziehen sich auf
den eingestellten Kameradrehsinn. Bei gespeicherten automatischen Auswertungen
lässt sich die Maximaldrehung über **Automatik neu auswerten …** neu berechnen.

Ausgangs- und Endwinkel stammen aus stabilen Abschnitten mit mindestens drei
Messpunkten über mindestens 50 ms und höchstens 5° Winkelspanne. Diese Werte und
die maximal zulässige Zeitlücke (anfangs 100 ms) sind einstellbar.
Zeitliche Kontinuität führt die Rohwinkel über ±90° hinaus fort. Fehlende Frames,
ungültige Messungen und uneindeutige 90°-Schritte unterbrechen diese Fortführung.
Die Bewegung muss vollständig und mit ausreichender Bildrate beobachtet werden;
eine zwischen Bildern versteckte große Drehung kann aus der Achsmessung allein
nicht ausgeschlossen werden. Das Verfahren bestätigt keine beliebige 3D-Pose.

Neue Kampagnen verwenden Auswertungsversion 3. Kurze innere Lücken werden nur in
bestätigten Ruhephasen toleriert: höchstens 20 ms (und nicht über der eingestellten
Zeitlückengrenze), höchstens zwei fehlende Bilder, davor und danach jeweils
mindestens 50 ms lückenlose stabile Winkel und zusammen höchstens 5° Winkelspanne.
Fehlende Winkel werden nicht interpoliert. Lücken während einer Drehung, größere
Lücken und Zeitstempelrücksprünge bleiben prüfpflichtig. Ungültiger Vor-/Nachlauf
außerhalb stabiler Messabschnitte wird nicht als unterbrochene Drehung gewertet;
gültige, noch bewegte Randabschnitte werden nicht weggeschnitten.

Bei regulär beendeten Aufnahmen kann Version 3 die Endlage schon vor dem
Nachlauf verwenden. Dafür müssen Ausgangslage, Drehung und mindestens 200 ms
stabile Endlage durchgehend beobachtet worden sein. Spätere Winkel müssen mit
der Endlage übereinstimmen, und kurze Lücken danach sind auf 40 ms und bis zu
zwei fehlende Bilder begrenzt. Bei erneuter Bewegung oder einer neuen Erkennung
nach dem Verlassen des Bildes bleibt der Versuch prüfpflichtig.

Mit **Automatik neu auswerten …** unter **Daten prüfen** lassen sich gespeicherte
Versuche mit der neuen Regel und einem gewählten Kameradrehsinn auswerten.
Die automatische Neuauswertung wird in einer separaten Datei gespeichert. Der
gewählte Drehsinn gilt auch für weitere Aufnahmen derselben Kampagne.
Der Filter **Abweichung zur Automatik** zeigt abweichende manuelle Entscheidungen.

Ein Abbruch mit `memory_limit` kann trotz unverändertem Kamera-Fehlerstatus
automatisch verwendbar sein: stabile Ausgangspose, durchgehend beobachtete
Winkelbewegung über 5° und anschließend mindestens 200 ms lückenlose stabile
Endpose bis zum letzten gespeicherten Bild. Höchstens das eine beim Abbruch
verworfene Schlussbild darf fehlen. Flache abgeschnittene Messungen, andere
Abbrüche, externe Stopps und Schreibfehler bleiben prüfpflichtig.
Blockierende Gründe und tolerierte Hinweise werden getrennt gespeichert und in
der Prüfung angezeigt; Exportfelder sind `quality_reasons`, `quality_warnings`
und `evaluation_version`.

Bestehende Kampagnen ohne Versionsangabe behalten Version 1 und den bisherigen
Aufnahmestart. Sie werden nicht automatisch neu ausgewertet. Originalmessungen,
Kamera-Abbruchgründe und manuelle Prüfentscheidungen bleiben erhalten.

Unsichere Winkelauswertung, fehlende stabile Abschnitte und unvollständige
Kameraaufnahmen werden mit Grund gespeichert und zur Wiederholung vorgemerkt.
Manuell als **Ungültig** markierte sowie übersprungene Versuchsplätze sind
ebenfalls offen. Eine gültige automatische oder manuelle Einstufung der letzten
Auswertung füllt den Versuchsplatz unabhängig vom Flip-Ergebnis.
**Die laufende Versuchsreihe wird dadurch nicht pausiert:** Sie führt zunächst
alle eingestellten Wiederholungen ihrer Druck-/Impulsdauer-Kombination aus.
Innerhalb derselben Reihe kann das nächste Bauteil während des Abschlusses
des vorigen Prüfvideos freigegeben werden. Bei gleichbleibendem Druck
beginnt die nächste bestätigte Kombination nach dem Rücklesen ohne zusätzliche
Druck-Einschwingzeit.

Unter **Kamera und Kampagne → Wiederholung offener Versuche** wählt man:

- **Am Kampagnenende gesammelt anbieten** (Vorgabe): Jede reguläre Reihe lässt
  sich per **Reihe starten** oder **Leertaste** freigeben. Nach der letzten Reihe
  startet **Wiederholungsrunde → Offene Versuche wiederholen** die Sammelrunde.
- **Nach jeder Versuchsreihe anbieten**: Offene Versuche können sofort
  wiederholt werden. **Nächste Reihe starten** oder **Leertaste** gibt die
  nächste Kombination direkt frei und verschiebt die offenen Versuche ans Ende.
  Bei automatischer Reihenfreigabe geschieht das automatisch, solange weitere
  reguläre Reihen geplant sind.

**Vorerst ohne Wiederholung weiter** verschiebt die Wiederholung. Am Ende bleibt
der Wiederholungsbutton verfügbar. Ein Klick am Kampagnenende fährt die offenen
Plätze in Rasterreihenfolge nacheinander ab. Die Druck-Einschwingzeit gilt auch
in der Wiederholungsrunde beim Wechsel des Drucks. Weitere Versuche derselben
Kombination werden direkt aufeinanderfolgend aufgenommen.
Jede Runde bearbeitet die zu Beginn offenen Plätze einmal. Erneut ungültige
Versuche bleiben für eine weitere Runde offen. Die Seite **Wiederholungsrunde**
zeigt gültige und offene Versuchsplätze, die verbleibenden Aufträge dieser Runde
und die aktuelle Kombination mit Livekurve an.
**Mit Kampagne verbinden** öffnet dort eine gespeicherte Kampagne und verbindet
bei Bedarf SPS und Kamera.

Wiederholungen bekommen neue Kennungen und verweisen über `replaces_trial_id`
auf die ursprüngliche Aufnahme; Rohdaten und alte Bewertungen bleiben erhalten.
Unter **Daten prüfen** trägt ihre Versuchskennung den Zusatz **Wiederholung**.
Der Hinweis am Eintrag nennt den vorherigen Versuch. Der Filter **Wiederholungen**
zeigt diese Aufnahmen gesammelt.
Eine manuelle Pause oder ein Verbindungs-, SPS- oder Speicherfehler unterbricht
weiterhin den Ablauf. Nach einer manuellen Pause startet **Versuch wiederholen**
den betroffenen Einzelversuch erneut. **Ohne Ersatz fortsetzen** lässt den Platz
für eine spätere Wiederholungsrunde offen.
Nach Verbindungsverlust erneut verbinden und **Kampagne wiederaufnehmen** wählen;
eine begonnene Sammelrunde wird ab dem nächsten offenen Auftrag fortgesetzt.

## 4. Speicherung und Datenprüfung

Neue Versuche verwenden standardmäßig **kompakte Prüfvideos**. Die Kamera schreibt
genau ein MP4 (`mp4v`) direkt in den reservierten Versuchsordner. Es gibt weder
unkomprimierte NPY-Einzelbilder noch eine zweite Kopie im Kamera-Repo. Der
Messbereich wird für das Video auf höchstens 960 Pixel an der längsten Seite
verkleinert; alle verarbeiteten Bilder bleiben enthalten. Winkelberechnung,
Klassifizierung und Export verwenden die ursprünglichen Messwerte und Zeitstempel,
nicht die komprimierten Videobilder. Die Video-Bildrate dient nur der Wiedergabe;
die genaue Zuordnung erfolgt über Zeitstempel und Frameindex im Manifest.

Die Videoaufzeichnung läuft bereits während des Durchlaufs im Hintergrund.
Geschriebene Bilder werden sofort aus dem begrenzten RAM-Puffer entfernt.
Encoderfehler werden separat gemeldet; Messwerte werden weiter protokolliert.
Es erfolgt kein automatischer Rückfall auf große Rohbilddateien. Die Anzeige zeigt
freien Speicher und eine ungefähre Kampagnengröße. Unter 1 GiB freiem Speicher
wird kein weiterer Versuch gestartet; es werden keine Daten automatisch gelöscht.

Neue Kampagnenordner unter `data/experiments/` erhalten automatisch einen Namen
aus dem STL-Dateinamen, dem lokalen Datum mit Uhrzeit auf die Minute und dem
Übergang, etwa `Kipphebel_2026-12-01_14-30_Pose-2-zu-5`. Bei manuellen Übergängen
enthält der Drehwinkel sein Vorzeichen, etwa `Kipphebel_2026-12-01_14-30_+180Grad`
oder `Kipphebel_2026-12-01_14-30_-180Grad`. Bei Namensgleichheit wird `_2`, `_3` usw.
angehängt. Ein Kampagnenordner kann vollständig verschoben werden. Interne
Referenzen bleiben relativ.

```text
campaign.json                Versionierter Plan, Metadaten, SI-Geometrie, Modellstand
progress.json                Anzeigezustand; abgeschlossene Versuche sind maßgeblich
assets/                      Kopien von STL, Roadmap und vorhandenem Consumer-Sidecar
trials/<trial_id>/
  trial.json                 Parameter, Rücklesen, Analyse, Status und Klassifizierung
  measurements.csv           Rohwinkel, fortgeführte Winkel, Qualität und Lückengründe
  capture-request.json       Reserviertes Aufnahmeziel mit Kampagnen-/Versuchskennung
  clip/manifest.json         Kameraformat v2: Zeitstempel, Messwerte und Videometadaten
  clip/review.mp4            Kompaktes Prüfvideo, nach Prüfung separat löschbar
  clip/measurements.jsonl    Fortlaufend geschriebenes Messjournal zur Wiederherstellung
  clip/capture.json          Metadaten für eine unterbrochene Aufnahme
  annotations.json           Versionierte manuelle Prüfentscheidungen
```

`campaign.json` enthält `schema_version=1`, Posen, STL-Hash und Importeinheit,
Material, Geometrie, Montage, Modellparameter, Kandidaten und analytische
Druckvorhersagen für jede Impulsdauer. Analytischer Druck und skalierter
SPS-Sollwert sind getrennt. Jeder Versuch enthält angeforderte und zurückgelesene
Parameter. Kamerazeiten sind monotone Hostzeiten und werden nicht als
synchronisierte SPS-Zeitbasis ausgegeben.

Speicherung und Abschluss laufen außerhalb des Qt-Threads. Metadaten werden
atomar veröffentlicht; unvollständige Versuche und temporäre Aufnahmeordner
werden nicht als abgeschlossen gewertet. Eine Wiederaufnahme prüft die
archivierten Assets und die Kamera-Konfiguration. Bereits abgeschlossene oder
bewusst übersprungene Versuchsplätze werden nicht erneut ausgeführt.

Unter **Daten prüfen** eine Kampagne öffnen oder die aktuelle Kampagne aus der
Durchführung übernehmen. Die Tabelle lässt sich nach Klassen, Prüfbedarf oder
Ausschluss filtern. Unter **Sortieren nach** stehen Aufnahmereihenfolge, Druck und
Impulsdauer zur Auswahl. Der Button daneben wechselt die Sortierrichtung.
**Rasterübersicht** zeigt je Druck und Impulsdauer die Anzahl **Kein Flip / Flip /
Overflip** für die gesamte Kampagne. Es zählen automatisch gültige und manuell
bestätigte Versuche. Die QuickInfo je Feld zeigt auch offene und ausgeschlossene
Versuche. Das Rasterfenster kann während der Datenprüfung geöffnet bleiben und
übernimmt die geprüften Ergebnisse beim Aktualisieren der Tabelle.
Der SPS-Druck steigt nach oben, die Impulsdauer nach rechts. Der ursprüngliche
Kampagnenbereich lässt sich über die Von-/Bis-Felder erweitern. Mit
**Referenz einpassen** wird der analytische SPS-Druck innerhalb der SPS-Grenzen
in den Druckbereich einbezogen. **Aufnahmebereich** stellt das ursprüngliche
Raster wieder her. Erweiterte Felder ohne Versuche zeigen einen Strich. Die
pinkfarbene Referenzlinie lässt sich über das Häkchen **Analytischer SPS-Druck**
ein- und ausblenden.
Winkelkurve und Prüfvideo sind über den Frame-Regler
gemeinsam durchsuchbar. Prüfentscheidungen werden mit einer Begründung gespeichert.
Wiedereinschließen ist ebenfalls möglich. Ursprüngliche Messwerte
und automatische Klassen bleiben unverändert.

Rechts in jeder Versuchszeile stehen **Not Flipped**, **Flipped**, **Overflipped**
und **Ungültig**. Ein Klick auf einen Klassenbutton speichert die gewählte Klasse
und gibt den Versuch fürs Training frei. **Ungültig** schließt den Versuch vom
Training aus und behält eine bereits vorhandene Klasse. Ein Klassenbutton kann
den Versuch später wieder freigeben.

Beim manuellen Bestätigen einer gültigen Flipklasse werden fehlende oder bisher
unsichere Winkelwerte automatisch aus einem passenden Messbereich gesucht.
Die Suche gilt auch für neue Aufnahmen. Sie hält die erste beobachtete stabile
Ausgangslage und die Bewegung zusammen und verlangt mindestens 200 ms stabile
Endlage. Spätere beobachtete Bewegung oder eine Abweichung von der bestätigten
Klasse verhindert das automatische Übernehmen eines abgeschnittenen Bereichs.
Eine von dir ausdrücklich gespeicherte Bereichsauswahl hat Vorrang.

Fehlt ein verlässlicher Bereich, bleiben Klasse und Freigabe erhalten, während
Zeile und Detailhinweis rot erscheinen: **Gültig · Winkel fehlen**. Der Filter
**Winkelwerte fehlen** sammelt diese Fälle. Sie bleiben für die Klassifikation
nutzbar und werden nicht automatisch ausgeschlossen; ein numerisches Winkelziel
ist weiterhin nicht vorhanden. Winkelwerte werden nicht erfunden.
Die frühere unterste Eingabezeile entfällt; die Prüfung erfolgt über die vier
Buttons direkt in jeder Versuchszeile.

Bei gültiger automatischer Auswertung ist die erkannte Klasse markiert und die
Spalte **Qualität** zeigt **Automatisch gültig**. Ein Klick auf den markierten
Button bestätigt die Klasse manuell. Die Qualität wechselt dann zu **Gültig**.
Bei unsicherer Auswertung ohne Prüfentscheidung bleibt die Auswahl offen. Die
Spalte **Grund** erläutert die automatische Unsicherheit und zeigt etwa bei
`memory_limit`, dass der Aufnahmepuffer voll war.

Wiederholtes Bestätigen derselben Bewertung mit unveränderter Klasse und
Begründung erzeugt keinen zusätzlichen Historieneintrag. Beim Wechsel zwischen
Freigabe und Ausschluss zeigt die Begründung den aktuellen Standardtext.
Eigene Notizen und die Historie früherer Entscheidungen bleiben erhalten.
Bereits angehäufte Standardtexte alter Prüfungen werden in Anzeige und Export
zusammengefasst.

Fehlen End- oder Maximaldrehung wegen einer unterbrochenen Winkelverfolgung,
bleibt eine manuell bestätigte Flipklasse für das Klassifikationsdataset nutzbar.
Die Messparameter und Geometriemerkmale fehlen dadurch nicht. Winkelwerte werden
nicht aus der Flipklasse abgeleitet oder durch Null ersetzt.

Mit **Winkel aus Messbereich übernehmen …** kann ein vorhandener Versuch gezielt
ergänzt werden. Der Dialog schlägt einen auswertbaren Abschnitt vor, zeigt ihn
grün in der vollständigen Winkelkurve und berechnet eine Vorschau. Erstes und
letztes Bild sind einstellbar. Mit **Speichern** wird der Bereich mit Ausgangslage,
vollständiger Flipbewegung und stabiler Endlage übernommen.
Lücken innerhalb des Bereichs werden weiterhin nach Version 2 geprüft; ein
ungeeigneter Bereich lässt sich nicht übernehmen. Die Flipklasse wird separat
bestätigt. Ein späterer fehlerhafter Nachlauf kann so außerhalb der bestätigten
Auswertung bleiben, ohne die Rohmessreihe zu verändern.

Bei Lücken während des Flips gibt es **Winkel manuell festlegen …**. Mit dem
Bildschieber das Maximum und die Endlage jeweils separat wählen und in der
passenden Zeile **Reglerbild übernehmen** klicken. Als Ausgangslage wird das
erste stabile Bild vorgeschlagen. Sie kann am Schieber neu gewählt werden.
Alternativ lassen sich die beiden Winkel direkt eingeben oder korrigieren.
Bei einer Lücke bestimmt der Kamerawinkel nur die kürzeste Winkeldifferenz.
Bei zusätzlichen 180° muss der Vorschlag anhand der Aufnahme korrigiert werden.
**Winkel speichern** übernimmt die beiden geprüften Werte unabhängig von der
Flipklasse. Die Maximaldrehung ist ein Betrag, die Enddrehung hat ein Vorzeichen.

Die bestätigten Werte und Grenzen werden mit Begründung, Konfiguration und
Prüfsumme der Messreihe in `angle_reviews.json` historisiert. Originalbewertung,
Klassifizierung und `measurements.csv` bleiben erhalten. **Winkelkorrektur
zurücksetzen** schaltet wieder auf die ursprünglichen Werte zurück und erhält
die Historie. Fehlende oder gelöschte Videos verhindern die Bereichsauswertung
nicht, solange das Messmanifest vorhanden ist. Geänderte Messwerte oder eine
geänderte Auswertekonfiguration machen eine alte Bereichsprüfung ungültig.

Der Export verwendet bestätigte Werte in `outcome_rotation_deg` und
`outcome_max_rotation_deg`; `outcome_source=reviewed_interval` sowie
`outcome_first_frame`/`outcome_last_frame` dokumentieren die Auswahl.
Bei manuell festgelegten Einzelwerten steht `outcome_source=reviewed_points`.
`outcome_initial_frame`, `outcome_peak_frame` und `outcome_final_frame`
enthalten die gewählten Bildnummern, soweit vorhanden.
`automatic_outcome_*` enthält unverändert die ursprünglichen Winkelwerte.
`outcome_selection_method` unterscheidet einen manuell gewählten Bereich
(`manual_interval`) von der Suche nach einer bestätigten Klasse
(`automatic_after_label_review`). Automatisch gewählte Grenzen werden nicht als
explizit manuell bestätigter Bereich protokolliert. `angle_values_complete` und
`angle_review_required` kennzeichnen vorhandene beziehungsweise zu prüfende Werte.
Für ein späteres Modell mit numerischem Winkelziel dürfen nur Datensätze mit
einem tatsächlich vorhandenen, geeigneten Zielwert verwendet werden. Eine solche
fehlende Zahl erfordert keinen generellen Ausschluss aus der Klassifikation.

**Alle automatisch gültigen bestätigen** bestätigt alle noch ungeprüften Versuche
mit gültiger automatischer Auswertung und Flipklasse in der geöffneten Kampagne.
Der Tabellenfilter begrenzt diese Sammelaktion nicht. Bereits manuell korrigierte,
bestätigte oder ausgeschlossene Versuche werden übersprungen. Wiederholtes Klicken
erzeugt keine doppelten Bestätigungen; Originalmesswerte und automatische
Auswertungen bleiben unverändert.

Eine gespeicherte Flipklasse oder ein Ausschluss nimmt den jeweiligen unsicheren
Versuch aus der Wiederholungsliste. Anzahl und Freigabestatus in der
Durchführung werden direkt aktualisiert, auch bei bereits bestehenden Kampagnen.
Eine Prüfung mit Klasse **Zu prüfen** ohne Ausschluss bleibt offen. Bereits
vorgemerkte Wiederholungen werden vor dem Start erneut geprüft und beim
Wiederaufnehmen einer Kampagne bereinigt. Ein laufender Versuch wird durch die
Prüfung nicht unterbrochen. Eine neue Druck-/Impulsdauer-Kombination benötigt
weiterhin ihre eigene Freigabe.

Nach einer gespeicherten Prüfung kann **Prüfvideo löschen** das ausgewählte Video
entfernen. **Geprüfte Videos dieser Kampagne löschen** entfernt die Videos aller
bereits geprüften Versuche. Die Bestätigung zeigt Anzahl, Speicherbedarf und
Kampagnenordner. Messwerte, Klassifizierung, Geometrie, Prüfentscheidungen und
Trainingsdaten bleiben erhalten; Winkelkurven und CSV-Export funktionieren weiter.
Eine fehlgeschlagene Löschung wird angezeigt und kann erneut versucht werden.

Vorhandene Aufnahmen im Kameraformat v1 mit NPY-Einzelbildern bleiben lesbar und
werden weder konvertiert noch durch die Video-Löschbuttons entfernt. Neue
Kampagnen benötigen die aktualisierte Kamera-GUI mit den Fähigkeiten
`review_video_v1` und `direct_trial_output`. Beide Programme nach dem Update neu
starten. Bei einem unterbrochenen Schreibvorgang wird beim Wiederaufnehmen der
Kampagne das Messjournal wiederhergestellt und der Versuch als abgebrochen
markiert. Kurzzeitige Windows-Dateisperren beim Abschluss werden erneut versucht;
bei anhaltender Sperre bleibt die Aufnahme im lesbaren Ordner `clip.tmp` erhalten.

### Winkelgeschwindigkeit

Unter **Versuche aufnehmen → Zusatzfunktionen → Winkelgeschwindigkeit** lässt
sich die Messung für neue Kampagnen einschalten. Sie ist standardmäßig aus.
Die Auswertung schätzt aus fortlaufenden Kamerawinkeln und den Zeitstempeln die
Geschwindigkeit während der Drehbewegung. Sie verwendet mindestens fünf Bilder
über mindestens 50 ms pro Schätzung und zeigt in **Daten prüfen** das Maximum und den
zeitgewichteten Mittelwert der Beträge in °/s an. Vor- und Nachlauf bleiben
außerhalb der Bewegungsphase.

Bei einer unterbrochenen Winkelverfolgung, zu kurzen Bewegung, Bildabständen
über 25 ms während der Bewegung oder reiner Einzelwinkelkorrektur bleiben die
Werte leer. Ein gültiger geprüfter Messbereich wird automatisch berücksichtigt.
Die Geschwindigkeitswerte führen zu keiner zusätzlichen Datenprüfung oder
Wiederholung. Im CSV stehen sie als optionale Zielwerte in
`outcome_max_angular_velocity_deg_s` und `outcome_mean_angular_velocity_deg_s`.
Kampagnen mit und ohne diese Werte können gemeinsam für den Flip-Klassifikator
verwendet werden.

**CSV exportieren** erzeugt eine Zeile pro Versuch, einschließlich
Ausschluss-/Prüfstatus. `input_*` bezeichnet Versuchsparameter, `feature_*`
geometrische und Modellmerkmale, `outcome_*` gemessene Ergebnisse. Kennungen und
Gruppenschlüssel verbinden Export und Originaldaten. Ein fehlender Messwert
wird nicht durch eine Nullmessung ersetzt.

Unter **Versuche aufnehmen → Zusatzfunktionen → STL-Formauswertung** lässt sich
die Auswertung für neue Kampagnen einschalten. Die Vorgabe ist aus. Unter
**Daten prüfen** lässt sich **STL-Formmerkmale ins CSV** für den aktuellen Export
umschalten. Das funktioniert auch bei älteren Kampagnen. Bei ausgeschalteter
Auswertung entfallen Berechnung und Spalten `feature_shape_*`.

Ist die Auswertung eingeschaltet, berechnet der Export für geschlossene
STL-Modelle einheitlich `feature_shape_*`.
Die Auswertung verwendet die archivierte Geometrie und passt einen Referenzkörper
aus einem typischen, entlang einer Achse verlängerten Querschnitt an. Bei
abgestuften, stark unregelmäßigen oder durchgehend veränderten Formen kann diese
geometrische Schätzung vom konstruktiven Grundkörper abweichen.

- `removed_volume_mm3` misst fehlendes Material innerhalb der Referenz.
  `added_volume_mm3` misst Material außerhalb der Referenz. Die
  `*_volume_fraction`-Werte beziehen sich jeweils auf deren Volumen.
- `*_axis_min_mm` gibt den kleinsten Abstand zur Kippachsgeraden an.
  `*_axis_rms_mm` gibt den quadratischen Mittelwert der Abstände über das gesamte
  jeweilige Abweichungsvolumen an. Bezug ist die gewählte Kippkante der Startpose.
  Bei null Abweichungsvolumen oder fehlender Achse bleiben die Abstände leer.
- `reference_iou` ist das Verhältnis von Schnittvolumen zu Vereinigungsvolumen
  des Bauteils und der Referenz. `1` bedeutet vollständige Übereinstimmung.
  Bei fehlender oder nicht auswertbarer STL ist `status` auf `unavailable` gesetzt.

Für die 39 bekannten Werkstücke aus dem BiBaZu-Katalog ergänzt der Export
`feature_catalog_*`. Die Zuordnung verwendet den SHA-256 der STL und die Einheit
Millimeter. Sie gilt beim Export auch für bestehende Kampagnen. Bei unbekannter
Geometrie bleiben die Felder leer.

- `id`, `base_section`, `base_width_mm`, `base_depth_mm`, `base_height_mm` und
  `base_volume_mm3` beschreiben den nominalen Grundkörper. Die Abmessungen beziehen
  sich auf den Grundkörper im CAD und sind unabhängig von der Versuchspose.
- `feature_position` übernimmt die Katalogkennung `internal` für `i` bzw.
  `external` für `a`.
- `removed_volume_mm3` misst den Teil des Grundkörpers, der im STEP-Modell fehlt.
  `added_volume_mm3` misst den Teil des STEP-Modells außerhalb des Grundkörpers.
  Die beiden `*_volume_fraction`-Felder beziehen sich jeweils auf das Volumen des
  nominalen Grundkörpers.
- `max_axial_overhang_mm` ist der größte Überstand über eine der sechs Seiten der
  achsenparallelen CAD-Umgrenzung des Grundkörpers. Material außerhalb eines
  runden oder dreieckigen Grundkörpers kann innerhalb dieser Umgrenzung liegen.

Die Werte stammen aus den gepaarten STL-/STEP-Dateien des Workpiece Catalog in
`Dashas_drop_sim/Workpieces_STL_STEP`. Mit
`python tools/build_workpiece_catalog.py <Katalogordner>` lässt sich die Tabelle
in einer Python-Umgebung mit `cadquery-ocp` neu berechnen. Die Trainingsanwendung
liest die mitgelieferte Tabelle für den CSV-Export. Die Eingabemerkmale von
`physics-axis-v3` sind im nächsten Abschnitt beschrieben.

## 5. Flipklassifikatoren trainieren

1. Unter **Modelltraining** mit **Alle aus Ausgabeordner hinzufügen** die Kampagnen
   direkt im eingestellten Ausgabeordner übernehmen. **Ordner mit Kampagnen auswählen …**
   durchsucht auch Unterordner, etwa in einem Archiv. Einzelne `campaign.json`-Dateien
   oder die unter **Daten prüfen** geöffnete Kampagne lassen sich ebenfalls hinzufügen.
   Markierte Einträge über **Auswahl entfernen** aus der Trainingsliste nehmen.
   Kampagnen verschiedener Bauteile ergeben einen gemeinsamen Datensatz.
2. Unter **Merkmalsatz** zwischen **Reines ML · 20 Merkmale**,
   **Semi-PI · 26 Merkmale** und **Voll-PI · 29 Merkmale** wählen.
   Voll-PI ist die Standardauswahl. Alle drei Varianten enthalten die STL-Füllgrade.
   **Daten einlesen** zeigt die Klassen je Bauteil und die Ausschlussgründe.
   Das Training verwendet bestätigte SPS-Sollwerte und gültige automatische oder
   manuelle Flipklassen. Manuell geprüfte Klassen bleiben ohne End- und
   Maximaldrehung verwendbar. Simulierte Versuche werden ausgespart.
3. Unter **Reines ML**, **Semi-PI Features** beziehungsweise **Physics-Informed Features**
   Gaußprozess, Random Forest oder **MLP, 2 Schichten** auswählen. Das MLP hat 32 und
   16 Neuronen in den versteckten Schichten und verwendet Tanh, L-BFGS,
   Standardisierung und L2-Regularisierung `alpha=300` im Standardprofil. Das Brier-optimierte Profil verwendet `alpha=100`. Einen Modellnamen eingeben und
   **Trainieren und speichern** starten. Pro Modell und Merkmalsatz läuft ein Fit
   auf allen verwendbaren Versuchen. Mehrere ausgewählte Modelle können parallel
   trainieren.
   Erforderlich sind `flipped` und mindestens eine Gegenklasse (`not_flipped`
   oder `overflipped`) im gesamten ausgewählten Datensatz. Pro Bauteil kann die
   Klassenverteilung unterschiedlich sein. Bei zwei vorhandenen Klassen weist AutoTune
   die unbeobachtete Klasse als fehlende Schätzung aus. Für den Gaußprozess sind
   höchstens 10.000 verwendbare Versuche pro Lauf möglich. Größere Datensätze erhöhen
   die Trainingsdauer und den Speicherbedarf der Gaußprozess-Modelle.
   Nach Änderungen in der Datenprüfung die Daten erneut einlesen.
   Modelle unter **Residual Learning** vor dem Einlesen auswählen. Die gemeinsamen
   Merkmalsätze mit analytischem Druck verwenden für alle Modelle zwei zusätzliche Eingaben:
   die Differenz und das Verhältnis zwischen SPS-Druck und SPS-Referenzdruck der ersten Kippkante.
   Für Residual Learning wird außerdem der SPS-Referenzdruck selbst mit eingelesen, berechnet mit den
   Druckskalierungskoeffizienten der Kampagne. Bei älteren Archiven nennt der
   Bericht verwendete Standardwerte.
   Die aktuellen Koeffizienten enthalten die Kalibriergeraden für 20 ms, 30 ms
   und ab 40 ms. Für die Neuberechnung wird die jeweilige Impulsdauer verwendet.
   Ältere Modellartefakte mit einem einzigen Koeffizientenpaar behalten ihre konstante Skalierung.
   Der Random Forest verwendet standardmäßig 150 Bäume, mindestens 10 Versuche pro Blatt,
   die Hälfte der Merkmale je Baumaufteilung und Tiefe 5.
   Am Referenzdruck liefert der Physik-Prior 50 % `not_flipped`,
   49 % `flipped` und 1 % `overflipped`. Die gelabelten Einzelversuche korrigieren
   diese Ausgangswerte für die vollständige Zieldrehung. Der
   **Residual-Gaußprozess (Regression)**, das **Residual-MLP (Regression)** und
   der **Residual Random Forest** verwenden gemeinsam One-Hot minus Basisverteilung
   als Regressionsziel. Die rekonstruierte Wahrscheinlichkeit wird euklidisch
   auf den Wahrscheinlichkeitssimplex projiziert. Der GPR verwendet einen
   gemeinsamen RBF-Kernel mit Beobachtungsvarianz 5,0 und Jitter 1e-8, das MLP
   ein Netz mit 64 und 32 Neuronen und `alpha=300` im unveränderten scikit-learn-MLPRegressor.
   Die [Gradientenprüfung und der temporäre Vergleich](residual_learning.md#befund-zur-multi-output-gradientenskalierung)
   dokumentieren die versionsspezifische Multi-Output-Inkonsistenz und die
   Entscheidung für die Standardimplementierung. Der RF verwendet standardmäßig 150 Regressionsbäume
   mit mindestens 40 Versuchen pro Blatt, `max_features="sqrt"` und maximaler Tiefe 20.
   Die GP-Grenze von 10.000 Versuchen gilt auch für den GPR.
   Unter **Weitere Residual-Ansätze** bleiben der **Residual-Gaußprozess (Probit OvR)**
   und das **Residual-MLP (Logit)** mit ihren bisherigen mathematischen Definitionen
   verfügbar. Die [Residual-Regressionsarchitektur](residual_learning.md) beschreibt
   die vollständigen Einstellungen.
   Gespeicherte ordinale Gaußprozesse können weiterhin ausgewertet werden.
4. In AutoTune das Werkstück und seine Posen wählen und direkt **ML-Empfehlung …**
   öffnen. Im Dialog Aufbau und Bandgeschwindigkeit wählen, das Modell auswählen
   und das gewünschte Raster bewerten.

Alle regulären Klassifikatoren unterstützen die drei aktuellen Merkmalsätze.
Zu den Eingaben des vollständigen PI-Merkmalsatzes gehören die SPS-Sollwerte, der
analytische Überdruck für die jeweilige Impulsdauer sowie Druckdifferenz und Druckverhältnis.
Hinzu kommen Masse, Trägheitsmoment an der Kippkante, Hubhöhe, Hebelarm,
wirksame Düsenfläche, Zielwinkel, Offset,
Bandgeschwindigkeit, Verzögerung und drei binäre Merkmale für die Kippachse
(`rotation_axis_x`, `rotation_axis_y`, `rotation_axis_z`). So können die Modelle
achsenspezifische Einflüsse wie unterschiedliche Reibung aus den Versuchen lernen.
Länge, Breite und Höhe entsprechen den Ausdehnungen der STL entlang der Anlagenachsen
X, Y und Z in der Ausgangspose. Die Länge der ersten Kippkante stammt aus der
analytischen Kontaktgeometrie. Ein punktförmiger Kontakt erhält den Wert 0 mm.
Alle vier Abmessungen werden in Millimetern berechnet.
**Daten einlesen** berechnet die analytischen
Merkmale erneut aus der archivierten STL, Ausgangspose, Montage und den
aufgezeichneten SPS-Parametern. Die verwendeten Modellkoeffizienten stammen aus
dem aktuellen Bereich **Modell und Anlage**. Offset und aktive Düsen sind durch
den aufgezeichneten Versuchsaufbau vorgegeben. Die ursprüngliche Vorhersage im
Versuchsarchiv bleibt als Dokumentation erhalten.

Für die Neuberechnung gilt fest die beim Versuch archivierte Materialdichte der
jeweiligen Kampagne. Die Modellkoeffizienten und verwendeten Materialdichten
werden mit dem trainierten Modell gespeichert.
Die analytische Berechnungsgrundlage berücksichtigt die lokalen STL-Oberflächenabstände
auch an geneigten und zurückliegenden Flächen. Mit **Daten einlesen** wird die
wirksame Strahlfläche mit dem aktuellen Abwertungsfaktor neu berechnet. Beim Laden
exportierter Modelle verwendet die Anwendung die beim Training gespeicherte Berechnungsgrundlage,
einschließlich der früher auf Zylindermäntel beschränkten Abstandsgewichtung.

Historische Modelle mit `physics-axis-v3` (21 Merkmale) und
`physics-no-analytical-pressure-axis-v2` (18 Merkmale) verwenden die früheren
PI- bzw. Semi-PI-Eingaben ohne STL-Füllgrade. Die früheren gepaarten
Vergleichsexporte mit 21 und 29 Merkmalen bleiben auswertbar. AutoTune bewertet
das Raster aller unterstützten Modelle anhand der gespeicherten
Merkmalsdefinition. Der analytische Druck kann unabhängig davon für die Anzeige
in **Analytisch [mbar]** und die Referenzlinie berechnet werden. Ist die Berechnung
nicht möglich, erscheint `—`.

### Vergleich ML, Semi-PI und PI

Die drei regulären Klassifikatoren verwenden für diesen Vergleich die folgenden
aufeinander aufbauenden Merkmalsätze. Die Gruppierung ist eine semantische
Zuordnung. Die Reihenfolge im exportierten Modell bestimmt die Merkmalsversion.

| Gruppe | Merkmal (Spaltenname) | Einheit | Anzahl |
|---|---|---|---:|
| ML | SPS-Druck (`pressure_mbar`) | mbar SPS | 1 |
| ML | Impulsdauer (`pulse_duration_ms`) | ms | 1 |
| ML | Offset (`offset_mm`) | mm | 1 |
| ML | Bandgeschwindigkeit (`conveyor_speed_mm_per_sec`) | mm/s | 1 |
| ML | Verzögerung (`delay_ms`) | ms | 1 |
| ML | Zielwinkel (`target_angle_deg`) | ° | 1 |
| ML | Kippachse X, Y, Z (`rotation_axis_x`, `rotation_axis_y`, `rotation_axis_z`) | binär | 3 |
| ML | Abmessungen (`length_mm`, `width_mm`, `height_mm`) | mm | 3 |
| ML | STL-Füllgrade (`fill_h0_q0_l0` bis `fill_h1_q1_l1`) | 1 | 8 |
| zusätzlich Semi-PI | Masse (`mass_kg`) | kg | 1 |
| zusätzlich Semi-PI | Trägheitsmoment um die Kippachse (`inertia_axis_kg_m2`) | kg m² | 1 |
| zusätzlich Semi-PI | Schwerpunkt-Höhenzunahme (`delta_h_m`) | m | 1 |
| zusätzlich Semi-PI | Wirksamer Hebelarm (`lever_arm_m`) | m | 1 |
| zusätzlich Semi-PI | Wirksame Strahlfläche (`area_eff_m2`) | m² | 1 |
| zusätzlich Semi-PI | Kippkantenlänge (`tipping_edge_length_mm`) | mm | 1 |
| zusätzlich PI | Analytischer Überdruck (`analytical_gauge_mbar`) | mbar Überdruck | 1 |
| zusätzlich PI | SPS-Druck minus SPS-Referenzdruck (`pressure_difference_mbar`) | mbar SPS | 1 |
| zusätzlich PI | SPS-Druck geteilt durch SPS-Referenzdruck (`pressure_ratio`) | 1 | 1 |
| zusätzlich Residual PI | SPS-Referenzdruck (`reference_sps_mbar`) | mbar SPS | 1 |

| Merkmalsatz | Version | Anzahl |
|---|---|---:|
| Reines ML | `ml-fill-2x2x2-axis-v2` | 20 |
| Semi-PI | `semi-pi-fill-2x2x2-axis-v2` | 26 |
| Voll-PI | `physics-fill-2x2x2-axis-v4` | 29 |
| Residual PI | `residual-fill-2x2x2-axis-v4` | 30 |

Semi-PI stellt dem Modell physikalische Eingangsgrößen zur Verfügung, sodass es
den Zusammenhang mit dem Flip-Ergebnis selbst lernen kann. PI stellt zusätzlich
das Ergebnis des analytischen Kippmodells und daraus abgeleitete Druckmerkmale
bereit. Residual Learning nutzt den SPS-Referenzdruck für den physikalischen Prior.
Residual Learning ist in der Trainingsauswahl bei Voll-PI verfügbar (30 Merkmale).
Der Offset ist in sämtlichen vier Vergleichsmerkmalsätzen enthalten.
Bei ML und Semi-PI ist der analytische SPS-Druck im Empfehlungsdiagramm eine
optionale Vergleichskurve. Die Eingaben des Modells entsprechen weiterhin der
jeweiligen Merkmalsversion.

#### Versuchsstand vom 22.12.2026

Bei 7.698 Versuchen aus 35 Kampagnen an neun Bauteilen wurden alle fünf früheren
regulären Modelltypen mit ML, Semi-PI und PI trainiert. Für zwölf Varianten liegt
die vollständige Kreuzvalidierung mit fünf identischen Bauteilgruppen vor.
Die GP-Kreuzvalidierung wurde während der Aufnahme weiterer Daten nach je einer
Validierungsgruppe für ML und Semi-PI beendet.

| Modell | Flip-Brier ML | Semi-PI | PI | Log Loss ML | Semi-PI | PI |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0,17876 | 0,16516 | **0,14575** | 0,66698 | 0,61888 | **0,57992** |
| MLP 2 Layer | 0,17308 | 0,17581 | 0,17123 | 0,81245 | 0,82278 | 0,82265 |
| MLP 4 Layer | 0,17723 | 0,17979 | 0,17769 | 0,78460 | 0,79860 | 0,79719 |
| Ordinales MLP | 0,17240 | 0,17795 | 0,17715 | 0,79666 | 0,80082 | 0,81446 |

Der Random Forest profitiert am stärksten von PI und erreicht damit 73,30 %
Accuracy (ML 66,69 %). Das Vier-Schichten-MLP erreicht bei allen drei Merkmalsätzen
einen höheren Flip-Brier-Score und eine niedrigere Accuracy als das Zwei-Schichten-MLP.
Das ordinale MLP erreicht bei PI einen höheren Flip-Brier-Score als das normale MLP,
bei leicht günstigerem Log Loss und höherer Accuracy. Das gewählte Hauptkriterium
ist der Brier-Score der Flipwahrscheinlichkeit. Die Entscheidung für künftige
Vergleiche beschränkt die regulären Trainingsmodelle auf Gaußprozess, Random Forest
und das MLP mit zwei Schichten. Residual Learning bleibt als eigenständiger Ansatz
verfügbar. Die bisher exportierten Vier-Schichten- und ordinalen MLP-Modelle
werden im Modellkatalog ausgeblendet und die Artefakte bleiben auf dem Datenträger.

Ein zusätzliches Trägheitsmoment um die Schwerpunktachse verschlechterte den Log Loss
in 13 von 14 gepaarten Nicht-GP-Versuchen (Korrelation mit dem Kippachsenträgheitsmoment
0,999727). Es gehört daher zu keinem der Vergleichsmerkmalsätze.
Bei der zusätzlichen MLP-Untersuchung wurden Netzbreiten bis 256/128 Neuronen,
L2-Regularisierung von 0,1 bis 1.000, logarithmische Vortransformation, Tanh/ReLU und
L-BFGS/Adam getestet. Die beste explorative PI-Konfiguration nach Flip-Brier-Score
war 32/16, Alpha 300, Tanh und L-BFGS mit logarithmischer Vortransformation
(Brier 0,16873, Log Loss 0,81379). ReLU mit derselben Skalierung erreichte den
geringsten Log Loss dieser Zwei-Schichten-PI-Versuchsreihe (0,80828). Das reguläre
MLP verwendet die zuvor trainierte Standardisierung. Die explorativen Ergebnisse
beruhen auf denselben fünf Validierungsgruppen und werden mit weiteren Daten
erneut geprüft.

`physics-fill-2x2x2-axis-v4` ergänzt den Merkmalsatz um acht Materialanteile der vollständigen STL in ihrer
Ausgangspose an. Die eng umschließende Box wird entlang Höhe (H), Querrichtung (Q)
und Kippkante (L) halbiert. H zeigt von der aktiven Bandfläche weg, L folgt dem
vorzeichenbehafteten Drehbefehl und Q ergibt sich aus H × L. Jede Zelle enthält
32³ der insgesamt 64³ Voxelmittelpunkte. Ihr Wert ist der Anteil der im Material
liegenden Punkte. Die Spalten laufen von `fill_h0_q0_l0` bis `fill_h1_q1_l1`,
mit L als schnellstem Index. Die korrigierten Merkmalsversionen verwenden dieselbe
Voxelauflösung, berechnen Schnittpunkte gemeinsamer Dreieckskanten in einheitlicher
Richtung und entfernen den STL-Ursprungsversatz vor der Rotation. Die früheren
Füllgradversionen bleiben für gespeicherte Modelle verfügbar.

Beim Einlesen am IPC rekonstruiert das Training die Füllgrade aus den archivierten
Geometrie- und Prozessangaben. Bei 180° muss der Drehsinn aus dem Kandidaten oder
Drehbefehl hervorgehen. Der Bericht nennt betroffene Kampagnen und Versuchs-IDs,
wenn sich eine Konfiguration nicht eindeutig rekonstruieren lässt.

Ein neuer Modellordner enthält `model.skops`, `metadata.json` und den verwendeten
Trainingsdatensatz `training_snapshot.npz`. Dieser enthält Merkmale, Klassen,
STL-Hashes und Versuchskennungen.
Unter Windows liegt der gemeinsame Speicher standardmäßig in
`%APPDATA%/BiBaZuAutoTune/ml_models`. Die Metadaten dokumentieren
Modelltyp, Modellansatz, Merkmalsversion, Kampagnen und Bibliotheksversionen.
Für die Residual-Regressionsmodelle enthalten sie zusätzlich die tatsächlich
verwendeten Prior- und Regressor-Hyperparameter, beim GPR auch den optimierten Kernel.

## 6. Gespeicherte Modelle validieren

Unter **Modellvalidierung** lassen sich gespeicherte Modelle auswählen und unabhängig prüfen.

- **Kreuzvalidierung starten** liest den gespeicherten Trainingsdatensatz und hält in bis zu
  fünf Falten vollständige Bauteile anhand des STL-Hashes zurück. Ein Modellpaar für Physik
  und STL-Füllgrade verwendet dieselben Versuchs-IDs und Testwerkstücke. **Referenzmodelle
  für Residual Learning mitprüfen** ergänzt für den Residual-GP den bestehenden OvR-GP
  und den Probit-GP mit Mittelwert null. Beim Residual-MLP (Logit) ergänzt es das Netz mit
  Physikgewicht 0 und 1 sowie den Residual-GP (Probit OvR). Für die drei
  Residual-Regressionsmodelle wird der entsprechende direkte Klassifikator
  auf denselben Falten geprüft. Die Kreuzvalidierung klont bei allen
  Modellkonfigurationen den gespeicherten Klassifikator samt seinen
  Konstruktorparametern und bei Residual-Regression auch die innere Pipeline.
  Die initialen Kernelwerte, der Regressor und die Standardisierung werden
  je Trainingsfalte aus einer ungefitten Vorlage erstellt. Bei GPC-Referenzen
  berücksichtigt der Cache die Hyperparameter.
  Bei älteren Modellen stehen bereits gespeicherte Berichte zur
  Verfügung.
- **Externe Prüfung starten** lädt das fertige Modell, berechnet Vorhersagen für separat
  ausgewählte Kampagnen und bewertet die Versuche an neuen Bauteilen. Die Seite weist aus,
  wie viele Versuche zu Trainingsbauteilen oder Trainingskampagnen gehören. In die externe
  Bewertung gehen die übrigen Versuche ein.

Die Berichte zeigen Log Loss, den Brier-Score für `flipped` und die Konfusionsmatrix
gesamt, je Bauteil sowie für 90° und 180°. Der letzte Bericht je Prüfart liegt im
Modellordner in `validation.json` bzw. `external_validation.json`.
Bei Residual-Regression berichten beide Prüfarten zusätzlich den Anteil der
Simplex-Korrekturen oberhalb einer numerischen Toleranz von `1e-12` sowie
die mittlere und maximale euklidische Korrekturdistanz.

## Prüfung

```powershell
./.venv/Scripts/python.exe -m pytest -q tests/test_experiments.py tests/test_experiments_gui.py
./.venv/Scripts/python.exe -m pytest -q tests/test_experiments_faults.py
./.venv/Scripts/python.exe -m pytest -q tests/test_compact_experiments.py
./.venv/Scripts/python.exe -m ruff check src/bibazu_autotune_training
```

Die Tests verwenden Simulationen und berühren keine reale Anlage. Vor der ersten
Messkampagne ein kleines Raster mit mehreren Wiederholungen an der Anlage
aufnehmen und die Klassen anhand der Prüfvideos prüfen.
