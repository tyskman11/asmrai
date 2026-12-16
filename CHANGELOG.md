# Änderungsverlauf

## Unveröffentlicht

## 0.1.11 – 14.12.2026

- Testsuite repariert (84/84 grün): gemeinsamer Fixture legt eine Triggerbibliothek an, weil die Session-Erzeugung mindestens einen Bibliothekstrigger verlangt. Tests an Standard-ComfyUI-Port 8189, Blend-Relax 0.12/0.08 und die Regel „Blend nie Standardstimme“ angepasst; der GPU-Wartetest ist unabhängig von einem laufenden ComfyUI.
- Vision-Anbindung an den eigenen Vision-Dienst (`POST /api/analyze` mit Bearer-Schlüssel aus `VISION_API_KEY` oder `vision.api_key_file`). `vision.mode: openai` bleibt für einen direkten llama.cpp-Server möglich. Kein Zeitlimit mehr beim Warten auf Antworten (`vision.timeout_seconds: 0`), weil ein Bild auf der CPU Minuten dauert.
- Trigger-Erkennung aus markierten Beispielen (`detect.py`): Im Video lassen sich Stellen mit Trigger und Ohr markieren; der Job „Aus Beispielen erkennen“ lernt je Trigger einen eigenen Ja/Nein-Klassifikator auf 2-s-Fenstern, bewertet linken und rechten Kanal getrennt und findet so auch Mischungen. Liegen Erkennungen vor, baut die Bibliothek darauf statt auf den Clustern (Umbenennungen alter Cluster gelten dafür nicht).
- Das Vision-Modell darf Ton-Befunde nicht mehr ändern (`vision.override: false`): Stichproben zeigten, dass Qwen2.5-VL-3B häufig fälschlich `brushing`/`mic_brushing` meldet. Der Befund wird nur noch angezeigt.
- Bild/Ton-Abgleich: Keyframes werden mit `vision.image_width` (336 px) statt 512 px abgefragt, damit ein Bild auf der CPU schneller fertig wird. Der Vision-Dienst bricht Bilder nicht mehr nach 15 Minuten ab (`VISION_INFERENCE_TIMEOUT` optional).
- Bild/Ton-Abgleich läuft jetzt nur noch an den Original-Beispielen der Triggerbibliothek (bis zu 5 je Trigger) statt gleichmäßig über jedes Video: neuer Job „Bild/Ton abgleichen“ (Button im Profil des Creators). Er speichert nach jedem Bild, überspringt bereits beschriftete Zeitpunkte und baut danach die Bibliothek mit dem Bildbefund neu. Die gleichmäßige Vision-Analyse pro Video ist standardmäßig aus und nur auf ausdrücklichen Wunsch möglich.
- Bild/Ton-Abgleich der Triggererkennung (`crossmodal.py`): Jedes Audio-Segment erhält die Handlungen der Keyframes in seiner Nähe (bestätigte Nutzer-Labels haben Vorrang). Pro Klangcluster wird abgestimmt: Handlungen, die der Ton nicht unterscheiden kann (Ohr lecken/essen, Mundgeräusche), kommen aus dem Bild; mehrdeutige Tonklassen (Textur, Atem) folgen dem Bild; klare Ton-Befunde werden bei Widerspruch nicht überstimmt, sondern markiert. Jeder Bibliothekstrigger trägt `evidence` und zeigt in der Oberfläche „Bild bestätigt / korrigiert / widerspricht“. Cluster-Suffixe von `ear_licking`, `ear_eating`, `mouth_sounds`, `scratching` und `whispering` werden zusammengeführt.
- Reproduktionstraining vergleicht zusätzlich die Klangfarbe (MFCC) und verfeinert den besten Treffer in 16 lokalen Schritten.
- Test `test_no_automatic_priority…` ist nicht mehr vom Zeitverhalten abhängig.
- Review-Korrekturen: Triggereinträge mit ungültigem Namen blockieren die Bibliothek nicht mehr, stille Anschläge verfälschen die Abklingzeit nicht, „Nur Profil“ meldet den gestarteten Job, Hörprobe und Trainingsreferenz fangen unvollständige Daten ab, ComfyUI-Standardport in `start.py` ist 8189. Neuer End-to-End-Test rendert eine Session als hörbares Stereo-Audio.
- Versionsangaben in `__init__.py`, `pyproject.toml` und Changelog vereinheitlicht.

- Numerische Rundungsreste der Energiehüllkurve werden auf null begrenzt. Dadurch scheitert Triggertraining bei stillen Zwischenräumen nicht mehr mit einem Vergleich zwischen komplexen Zahlen und Fließkommazahlen.

- Triggertraining misst das Originalspektrum und die Lautstärkeverteilung. Eine gespeicherte spektrale Korrektur und Hüllkurvenanpassung wird in Bibliotheksprobe und Generator angewendet. Der angezeigte Zahlenwert ist ausdrücklich eine Merkmalsabweichung.

- Kurze trockene Anschläge werden mit einer feineren Energiehüllkurve vermessen, damit Fingernagelkontakte nicht als lang nachklingendes Metall klassifiziert werden.

- Trainierte Rezeptparameter bleiben beim Laden der Bibliothek erhalten. Materialwechsel und Zusammenführungen verwerfen veraltete Trainingsbewertungen.
- Der Generator übernimmt alle Syntheseparameter des Bibliotheksrezepts, einschließlich Zungenkontakt-Parametern.
- Ungültige Triggernamen werden bei der Generatorprüfung ausgeschlossen. Trainingsjobs erkennen parallel veränderte Bibliothekseinträge vor dem Speichern.

- Bestätigte Namen wie mic_licking und microphone_licking verwenden die Zungenkontakt-Synthese. Beim Wechsel der Synthesefamilie wird die Bewertung des alten Rezepts verworfen.

- Trigger-Rezepttraining erhält das zugeordnete Tapping-Material und bewertet jede Variante über dieselben drei Seeds. Fehlende Originalmessungen und ungültige Syntheseergebnisse werden als Fehler gemeldet.
- Parametergrenzen für Zungenkontakt-Synthese bleiben auch bei extremen Originalmesswerten gültig.

Dieses Projekt verwendet [Semantic Versioning](https://semver.org/lang/de/).

## 0.1.10 – 28.11.2026

- Modellabschluss nach einem NAS-Kopierfehler kann aus dem gespeicherten Checkpoint nachgeholt werden. Das Modellmanifest wird atomar veröffentlicht.
- XTTS-Jobs zeigen gemeldete Epochen, Schritte und letzte Aktivität. Die pauschale Fortschrittsangabe entfällt.
- Trainierte Stimmen erhalten einen Hörvergleich mit dem Originalclip und dessen Referenztext. Die Sessionansicht bietet die gewählte Stimme vor dem Audio-Rendering zum Anhören an.
- ComfyUI-Prompt-IDs werden zusammen mit dem Workflow gespeichert und bei Wiederaufnahme desselben Renderauftrags erneut verwendet.

- XTTS übernimmt Konfiguration und Vokabular ohne chmod/copystat, damit der Modellabschluss auf NAS-Freigaben funktioniert.
- XTTS-Jobs zeigen die letzte konkrete Fehlerzeile direkt an und übernehmen auch die Ausgabe beim Prozessende. Frühere Trainingsläufe werden beim nächsten Start nicht erneut ins Joblog eingelesen.

## 0.1.9 – 30.10.2026

- Porträt-Jobs erkennen den CPU-Modus von ComfyUI und reichen den Renderauftrag ohne GPU-Wartephase ein. Wartende Jobs zählen bei der GPU-Prüfung nicht als laufende Arbeit.
- Der XTTS-Trainer verwendet auf Linux einen kurzen temporären Pfad für Multiprocessing-Sockets.

### Hinzugefügt

- Die Triggerbibliothek stellt zu jedem belegten Trigger neben der Original-Audiohörprobe auch einen direkt abspielbaren Original-Videoausschnitt bereit. Beide Vorschauen werden bei Bedarf ausschließlich aus dem lokalen NAS-Quellvideo erzeugt; es werden keine Clips dauerhaft öffentlich abgelegt.
- Die Detailansicht eines Creator-Videos hat dieselbe Segment-Verifikation: Audio und Video des ausgewählten Analyseabschnitts sind gemeinsam abspielbar. Mit „Verifizieren“ in der Segmentliste wird der konkrete Quellausschnitt gewechselt.
- Jede Karte unter „Vision: prüfen & lernen“ zeigt jetzt zusätzlich zum Einzelbild den zugehörigen lokalen Audio- und Video-Prüfausschnitt. So lassen sich die Vision-Trigger vor der Bestätigung gegen das tatsächliche Geschehen kontrollieren.

### Behoben

- Die Bestätigen-Schaltflächen in den Vision-Karten besitzen einen eigenen Klickbereich über den eingebetteten Medien-Steuerelementen. Ihre Ereignisse werden nicht mehr von Audio, Video oder der Kartenansicht abgefangen.
- Die Bestätigung liest Trigger, Objekte und Einstellung nun ausschließlich aus der Karte des geklickten Frames. Damit tritt der Browserfehler `Cannot read properties of null (reading 'value')` nicht mehr auf.
- XTTS-Fine-Tuning startet den Trainer als Paketmodul statt über den direkten Dateipfad. Dadurch kann `asmrai/profile.py` nicht mehr das Python-Standardmodul `profile` beim PyTorch-Import überschreiben.

## 0.1.8 – 30.10.2026

### Verbessert

- „Rezept prüfen & neu nachbauen“ startet jetzt einen sichtbaren Hintergrundjob ohne Laufzeitlimit. Er passt das prozedurale Rezept anhand der Messwerte seiner lokalen Originalausschnitte an: Klangmitte, spektrale Breite, Resonanz, Anschlagrate, Regelmäßigkeit und Abklingzeit werden gegen mehrere Synthesevarianten bewertet. Das Original wird dabei weder kopiert noch zusammengeschnitten.
- Trigger-Segmente eines neuen Plans sind standardmäßig deutlich länger (Faktor 1,8, mindestens 8 Sekunden). Im Generator ist der Faktor von 1 bis 4 einstellbar und wird mit den Session-Einstellungen gespeichert und beim Wiederverwenden wiederhergestellt.
- Erzeugte Stimmen sind im Stimmen-Tab jetzt verwaltbar: XTTS-Mixe können aus ihrem gespeicherten Rezept neu erzeugt oder gelöscht werden; fertig trainierte XTTS-Modelle können neu trainiert oder entfernt werden. Beim Entfernen bleiben Einwilligungs-Referenzen und Datensätze erhalten, KI-Modelle fallen auf die eingebaute Standardstimme zurück.
- Jeder Bibliothekstrigger kann nun ausdrücklich mit seinen lokalen Originalausschnitten trainiert werden. Die Oberfläche zeigt Anzahl der Beispiele und den erreichten Merkmalsabstand. `ear_licking` besitzt dabei einen separaten, nicht-perkussiven Zungenkontakt-Syntheseweg mit trainierbarer Feuchte, Luftanteil, Kontaktlänge und Formantbewegung; er wird nicht mehr nur als leiseres `mouth_sounds` erzeugt.

### Behoben

- Die Original- und Nachbau-Hörproben der Triggerbibliothek verwenden hinter dem geschützten Zugriff nun ebenfalls relative Medienpfade. Dadurch verlieren die Audio-Player den Gate-Präfix nicht mehr und können tatsächlich zum Vergleich geladen werden.

## 0.1.7 – 29.10.2026

### Behoben

- Die Hörproben im Stimmen-Tab verwenden jetzt einen relativen Medienpfad. Zuvor verlor ein absoluter `/media/...`-Pfad die geschützte ASMRAI-Gate-URL; Browser erhielten dadurch leere Player, obwohl die WAV-Dateien und der Server-Endpunkt funktionierten.

- Für dokumentiert freigegebene Creator-Stimmen steht jetzt ein echter lokaler Coqui-XTTS-Fine-Tuning-Job bereit. Er validiert bzw. erstellt zunächst kurze, konsistente Sprachclips, nutzt den offiziellen installierten XTTS-Trainer und schreibt sein vollständiges Protokoll sowie das Modell-Manifest nach `data/voice_models/`. Der CPU-Lauf besitzt ausdrücklich kein Timeout; er endet nur bei Erfolg, einem echten Trainerfehler oder manuellem Abbruch.

- Interne Analyse-Cluster wie `rustle_dull`, `rustle_bright`, `brushing_bright` und `breath_bright` werden nicht mehr als scheinbare Triggernamen angezeigt. Sie werden dauerhaft auf den erkannten Trigger (`crinkle`, `brushing` bzw. `breath`) normalisiert und vorhandene gleichnamige Einträge werden mitsamt Segmenten, Beispielen und Messwerten zusammengeführt.
- Eine alte Selbstzuordnung wie `rustle_dull → rustle_dull` blockiert die Normalisierung nicht mehr. Das gilt beim Start für alle bereits gespeicherten Creator-Bibliotheken und bei jeder zukünftigen Profil-Neuberechnung.
- Ein bestätigter Triggername `squishy` verwendet nun einen eigenen weichen Druck-/Release-Nachbau statt fälschlich den Brushing-Syntheseweg.
- `tapping_sticky` wurde von der falschen Fingernagel-Zuordnung entkoppelt. Er nutzt nun den eigenen Materialweg `sticky` (weicher, gedämpfter Druck-/Release-Kontakt) und ist im Generator gezielt auswählbar.
- Eine Regression deckt nun den Neuanlagepfad ab: Wird bei einem neu angelegten Creator ein gemessener Tapping-Cluster zu `tapping_sticky` bestätigt, bleibt die Zuordnung `sticky` auch nach der nächsten Profil-Neuberechnung erhalten.
- ComfyUI-Renderjobs haben kein Gesamtzeitlimit mehr. Sie bleiben bei langen Modell-Ladezeiten oder einer externen ComfyUI-Warteschlange aktiv und enden nur bei einem echten Workflow-Fehler oder manuellem Abbruch.
- Die Nachbau-Hörprobe misst Pegel und Stereo-Bewegung jetzt am direkt daneben liegenden lokalen Originalausschnitt. Zuvor wurde nur das Mono-Klangbild gemessen; sehr leise Nahmikro-Trigger konnten dadurch trotz korrekter Klangfamilie zu laut und räumlich unpassend klingen. Die Länge der Hörprobe folgt außerdem dem gewählten Originalausschnitt.
- Die ComfyUI-Montage enthält keine künstliche Rückwärts-/Ping-Pong-Schleife mehr. Jeder erzeugte Clip bleibt in seiner natürlichen zeitlichen Richtung; Prompts verbieten Stillbild-/Zoom-only-Bewegung ausdrücklich und verlangen eine fortlaufende sichtbare Handlung.
- AI-Modelle mit importierten, gesichtstauglichen Bildern zeigen ihre Look-Referenzen nicht mehr fälschlich als „kein Look-Modell“ an. Die Referenz-Looks sind die verwendbare Grundlage für ComfyUI; ein separates trainiertes Look-Adaptermodell ist nicht erforderlich.
- Stimmenmischungen aus gemittelten XTTS-Latents werden nicht mehr automatisch als Standardstimme eines AI-Modells eingesetzt. Neue Sessions bevorzugen eine einzelne freigegebene Referenzstimme; automatische zusätzliche Flüster-Rauschbearbeitung ist aus, damit Timbre und Verständlichkeit erhalten bleiben.
- Der Stimmen-Tab bietet nun zu jeder Stimme eine direkt abspielbare Hörprobe: bei freigegebenen Stimmen eine bereinigte Original-Referenz, bei eingebauten Stimmen ein XTTS-Beispiel und bei Mixes deren erzeugte Mix-Hörprobe. Dadurch lässt sich Qualität vor der Sessionerzeugung vergleichen.

## 0.1.6 – 28.10.2026

### Behoben

- „Umbenennen & zusammenführen“ kann nun tatsächlich mehrere gemessene Quell-Trigger unter einem Namen zusammenführen. Eine frühere Datenbank-Eindeutigkeitsregel für den Zielnamen verhinderte dies fälschlich; sie wird beim Start migrationssicher entfernt.
- Ein bereits zusammengeführter Trigger bleibt auch nach einer weiteren Umbenennung zusammengeführt: sämtliche Quellzuordnungen werden gemeinsam fortgeschrieben, statt nach einer Profil-Neuberechnung wieder auseinanderzufallen.
- Der Generator ist in nachvollziehbare Schritte gegliedert und erklärt, welche Werte automatisch ergänzt werden. Jede bestehende Session bietet nun „Einstellungen übernehmen“, um Stil, Trigger, Stimme, Sprache, Seed, Materialien und weitere Planwerte als editierbare Vorlage für eine neue Session zu laden.
- Alle vorhandenen Audio-Trigger der Creator-Bibliotheken wurden einmal durch die dauerhafte Rezept-Reparatur geführt. Neue oder neu berechnete Profile sowie jede Umbenennung durchlaufen denselben Pfad automatisch.
- Die Nachbau-Synthese nutzt bei Tapping, Rustle/Crinkle, Brushing und Atem nun die gemessene Klangmitte statt pauschal helle Hochton-Bursts. Dull-Rustles werden nicht mehr als schnelle, grelle Klickfolge erzeugt; ein `tapping_phone` wird als gedämpfter Kunststoffkontakt statt als Glas behandelt.
- Jede Nachbau-Hörprobe kalibriert ihr neues, prozedurales Signal zusätzlich mit Messwerten aus dem daneben stehenden lokalen Originalausschnitt. Es wird kein Quellaudio in den Nachbau kopiert oder zusammengeschnitten.
- Die Hörproben verwenden künftig bei Mund-/Ear-Triggern auch die gemessene Klangmitte und Ereignisrate; Brushing verwendet die gemessene Strichrate. Das betrifft alte und neu angelegte Creator-Bibliotheken gleichermaßen.
- Unter einem umbenannten Trigger steht nun ausdrücklich die wirksame <em>Synthese</em> samt Material. Die frühere, unbeschriftete Herkunftsklasse konnte fälschlich wie eine erneute Fehlzuordnung wirken.
- Der Generator verwirft nicht mehr gültige oder unvollständige Bibliothekseinträge vor der Anzeige. Eine alte Auswahl zeigt nun die konkret entfernten Trigger an; eine Server-Prüfung nennt sie ebenfalls einzeln statt der bisherigen pauschalen Fehlermeldung.
- Die Session-Prüfung sammelt gleichnamige, gültige Rezepte über Creator hinweg und markiert sie dabei korrekt als gefunden. Dadurch löst eine gültige Checkbox-Auswahl nicht mehr fälschlich „nicht mehr in der Triggerbibliothek“ aus.
- Die Job-Reihenfolge ist jetzt global: Nr. 1 steht oben und ↑/↓ verschiebt wartende Jobs über alle Jobarten hinweg, nicht nur innerhalb einer Art.
- Eine explizite Trigger- oder Materialauswahl fällt nicht mehr auf andere erkannte Rezepte zurück. Besonders `glass` kann nicht mehr entstehen, wenn es nicht ausgewählt ist.
- Nail-Tapping wird nun als kurzer, breitbandiger Fingernagelkontakt ohne sinusförmigen Resonanzkörper synthetisiert; die Glas-ähnliche Nachklingphase entfällt.
- Eine aktivierte Sprachoption bleibt auch bei Persona-Stilen ohne den Profil-Trigger `speech` erhalten. Dadurch wird die gewählte Creator-Stimme tatsächlich in neu erzeugte Pläne aufgenommen.
- Ein Neuplan verwirft jetzt Verweise auf Audio und Video des alten Plans, damit nie Medien eines vorherigen Plans abgespielt werden.
- ComfyUI-Videojobs protokollieren die Prompt-ID und einen fortlaufenden Wartegrund. Ein langer lokaler Render sieht dadurch nicht mehr wie ein stillstehender Job ohne Ursache aus.
- Der Generator unterscheidet jetzt konkrete Audio-Rezepte von sichtbaren Vision-Triggern; ausgewählte sichtbare Trigger steuern die Bild-/Video-Prompts, ohne als Audio-Tatsache ausgegeben zu werden.

### Verbessert

- Stil-Profil und erkannte Trigger sind im gemeinsamen Tab „Triggerbibliothek“ zusammengeführt. Dort können bestätigte Audio-Trigger umbenannt, mit ihrem lokalen Original verglichen und als neue Nachbauvariation angehört werden.
- Ein bestätigter semantischer Name wie `ear_licking`, `ear_eating` oder `mouth_sounds` ersetzt nun eine zuvor falsche Tapping-/Glas-Rezeptzuordnung durch einen passenden, eigenen Syntheseweg. Gleich benannte Bibliothekseinträge mehrerer Creator werden bei der Sessionerzeugung gewichtet zusammengeführt.
- Der Ear-/Mouth-Nachbau enthält keine harten Smack- oder Schlagtransienten mehr; die Hörprobe nutzt einen deutlich niedrigeren Pegel, damit ein leiser Nahmikro-Trigger nicht wie lautes Tapping wirkt.
- `whispering` wird als eigener, leiser Flüsterklang statt als Tapping/Glas behandelt. Die Profil-Neuberechnung läuft nun als sichtbarer Hintergrundjob, damit der Button nicht mehr wegen der langen Berechnung scheinbar blockiert.
- Bestätigte Grundtypen `scratching`, `brushing`, `breath` und `crinkle` (auch mit Variantensuffixen) überschreiben nun ebenfalls alte Tapping-/Glas-Rezepte.
- Semantische Korrekturen behalten nun die am Originalcluster gemessenen Werte für Helligkeit, Rate, Regelmäßigkeit, Abklingen, Pegel und Breite bei; nur Klangfamilie und unpassendes Material werden ersetzt.
- Werden mehrere Audio-Cluster mit demselben bestätigten Triggernamen versehen, führt die Bibliothek sie nun zu einem gewichteten Eintrag mit kombinierten Segmenten, Messwerten, Beispielen und Synthese-Rezept zusammen.
- Der Generator akzeptiert nur noch mindestens einen zuvor identifizierten Audio-Trigger aus der Bibliothek. Breite Kategorien allein erzeugen keine nicht verifizierten Trigger mehr.
- Der Generator zeigt erkannte Trigger als Checkboxen statt einer Mehrfachliste. Die Auswahl ist die Vereinigung aller Creator-Profile: Ein Trigger kann deshalb auch bei einem anderen gewählten Stil erzeugt werden, wenn er nur bei einem anderen Creator erkannt wurde.
- Leere Titel und Themen werden aus Stil, Trigger und Seed automatisch nachvollziehbar gefüllt.
- Neue Audios folgen nun einem Ablauf mit einmaliger Begrüßung am Anfang, abwechslungsreichen Textzeilen, begrenztem Sprachanteil und einem Schluss statt zufällig wiederholter Textbausteine.
- Freigegebene Creator-Stimmreferenzen erhalten nur noch einen sehr niedrigen zusätzlichen Whisper-Effekt. Das verhindert die zuvor künstlich-rauschige Stimme.
- Video-Renderings bieten echte nachträgliche Kamera-Pans links/rechts, wenn das lokale Videomodell selbst bei einem Pan-Prompt statisch bleibt.
- Nail-Tapping wurde klanglich von resonantem Glas entkoppelt: kürzerer, trockener Kontakt mit feiner Kratztextur statt langem Klingeln.
- Die Planansicht zeigt die tatsächlich verwendete Stimme, Sprachoption, Whisper-Anteil, Audio-Trigger, Materialien, Thema und Seed; jede Planzeile enthält zudem die wirksamen Klangparameter.
- Im Ablauf-Balken lassen sich Segmentgrenzen mit den weißen Griffen verschieben. Die zwei angrenzenden Trigger ändern ihre Länge, die Gesamtdauer bleibt gleich; vorhandenes Audio/Video wird korrekt als veraltet behandelt und muss danach neu gerendert werden.
- Neue ComfyUI-Renderings starten mit sechs statt drei eigenständigen Aktionsclips. Die Generator-Ansicht erklärt den Qualitäts-/Renderzeit-Kompromiss; die Clips folgen der Reihenfolge der geplanten Trigger statt einer zufälligen Wiederholung.

## 0.1.5 – 26.10.2026

### Verbessert
- Wartende Jobs können im Dashboard nun einzeln mit ↑/↓ umsortiert werden. Die gewünschte Reihenfolge bleibt auch nach einem Neustart erhalten; voneinander unabhängige Jobarten bleiben parallel.
- Die Vision-Analyse prüft 24 statt 12 gleichmäßig verteilte Keyframes je Video. Kurze sichtbare Handlungen werden dadurch seltener übersprungen.
- Der kontrollierte Vision-Katalog kennt nun `mouth_sounds`, `ear_licking` und `ear_eating`; sie werden in Prüfungen, Katalogen und Bild-Prompts nicht mehr verworfen.
- Die Systemdiagnose zeigt den Zustand des Vision-Dienstes getrennt von LLM und ComfyUI an.
- Das Dashboard hat den Tab „Erkannte Trigger“. Er zeigt die konkret gemessenen Audio-Rezepte sowie sichtbare Vision-Treffer je Creator und kann einen Audio-Trigger unmittelbar an den Generator übergeben.
- Nach dokumentierter Creator-Stimmfreigabe erzeugte Referenzstimmen sind als zulässige eigene Stimmen im Generator und für KI-Modelle auswählbar.
- Der Generator löst leere Stil-, Stimmen- und Creator-Gesichtsangaben reproduzierbar per Session-Seed auf: bevorzugt mit einer freigegebenen Referenz des gewählten Creators, sonst aus zulässigen lokalen Alternativen.
- Creator-Gesichter und -Stimmen werden im Generator nach Creator benannt statt als anonyme Dateinamen angeboten. Das verwendete Vision-Modell und die Keyframe-Anzahl sind dort ebenfalls sichtbar.

### Behoben

- Ein vom Zugriffsproxy umgeschriebener ComfyUI-Pfad konnte fälschlich als bereite API gelten. Nur lokale JSON-Antworten von ComfyUI werden nun akzeptiert; Workflow-HTTP-Fehler enthalten die genaue Dienstantwort im Joblog.
- ComfyUI prüft vor einem Render die erforderlichen LTX/GGUF-Knoten und nennt fehlende Erweiterungen mit der konkreten Neustartmaßnahme.

### Hinweise

- Ein einzelnes Standbild kann ein reines Mundgeräusch nicht verlässlich beweisen. Solche Labels werden nur bei sichtbarer Handlung vorgeschlagen und müssen für Trainingsdaten geprüft werden.

## 0.1.4 – 21.10.2026

### Hinzugefügt

- Die Creator-Pipeline analysiert zusätzlich Video-Keyframes mit einem lokalen Vision-Modell und erstellt daraus einen Katalog für sichtbare Trigger, Requisiten, Bildausschnitt, Licht und Umgebung.
- ASMRAI verwendet den separat gestarteten SeriesAI-Vision-Dienst auf dem NAS; Bild- und Videoanalyse verlassen das lokale System nicht.

## 0.1.3 – 19.10.2026

### Behoben

- Der NAS-Pool überspringt beim Linux-Start die lokale Windows-Portable-Version von ComfyUI. Dadurch startet der ASMRAI-Webserver auch dann, wenn ComfyUI nur auf dem Windows-Rechner verfügbar ist.
- Der ComfyUI-Watchdog läuft ausschließlich unter Windows und kann den NAS-Server nicht mehr durch wiederholte Fehlstarts blockieren.

## 0.1.2 – 18.10.2026

### Behoben

- Ein zweiter Start erkennt die bereits aktive lokale WebUI und beendet sich sofort, statt eine konkurrierende SQLite-WAL-Verbindung auf dem NAS zu öffnen.
- `doctor` fragt bei einer laufenden Instanz deren System-Check ab und benötigt keine zweite Datenbankverbindung.
- Creator-Videoquellen sind auf den konfigurierten NAS-Stamm begrenzt.

### Geändert

- Videoordner können im Dashboard nur noch über den NAS-Ordnerwähler ausgewählt werden; die Texteingabe ist gesperrt.

## 0.1.1 – 17.10.2026

### Behoben

- HTTP-Anfragen mit ungültiger oder zu großer `Content-Length` werden sauber abgewiesen.
- Ungültige Medien-Byte-Ranges liefern `416 Range Not Satisfiable`, statt einen Handler-Fehler auszulösen.

### Verbessert

- Beim Programmstart wird eine datensparsame Laufzeitdiagnose (ASMRAI-, Python- und Betriebssystem-Version sowie Log-Ordner) geschrieben.
- Jeder CLI-Aufruf wird mit seinem Befehl im zentralen Log protokolliert.

## 0.1.0 – 01.10.2026

### Hinzugefügt

- Lokale WebUI, Creator-Analyse, Stilprofile und prozedurale binaurale ASMR-Session-Erzeugung.
- Fortschrittsfähige Hintergrund-Jobs, SQLite-Datenhaltung sowie Fehler-, Analyse- und Gesamtlogs.
- Optionale lokale Whisper-, XTTS-, LLM- und ComfyUI/LTX-Integration.
