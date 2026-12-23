# Bericht: Blitz-Zeichen in den Zürcher Adressbüchern mit PaddleOCR lesen

*Stand 4. Dezember 2026, Nachtrag Hörer 📞 vom 23. Dezember 2026 (unten).*

## Kurz

- Das feinabgestimmte Modell liest ⚡ auf zurückgehaltenen Seiten mit **99,5 % Precision und 99,7 % Recall**. Die
  Zeichenfehlerrate (CER) sinkt von 3,36 % auf **0,25 %**.
- Es ersetzt `latin_PP-OCRv5_mobile_rec` ohne Codeänderung: gleicher Modellname, `model_dir` auf
  `modell/latin_PP-OCRv5_mobile_rec_blitz` setzen.
- Für 1882–1957 wird damit der Sprachmodell-Aufruf je Zeile überflüssig, der bisher nur die Symbole lieferte.
- Training: 2 h 9 min auf einer NVIDIA L4 (Hugging Face Jobs), **1,72 USD**.
- Offen: Telefonhörer 📞 (ab 1958) kennt das Modell noch nicht. Die Zeiger ☞ ☜ sind zu selten, um sie verlässlich zu lernen.

## Ausgangslage

Eine OCR-Pipeline für die Adressbücher arbeitet in drei Schritten:

1. Ein klassisches Layout teilt die Seiten in Spalten.
2. Kraken findet die Zeilen.
3. PaddleOCR (`latin_PP-OCRv5_mobile_rec`) liest jede Zeile.

Weil Paddle die Symbole nicht kennt, wird jede Zeile zusätzlich an ein grosses Sprachmodell geschickt. Dessen
Symbole werden danach in den Paddle-Text eingesetzt. Gemessen liest das Ausgangsmodell **keinen einzigen Blitz**: An
seiner Stelle steht meist nichts (325 von 389), sonst `-`, `M` oder `$`.

## Vorgehen

### Zeilen-Ground-Truth

Die Ground Truth des Adressbuch-Projekts ist nach **Einträgen** gegliedert. Bindestriche sind aufgelöst, und
Koordinaten fehlen. Für ein Zeilenmodell braucht es Zeilenbild und Zeilentext. Der Weg dahin:

1. **Zeilenbilder:** derselbe Zeilenfinder wie in der Pipeline (Kraken BLLA mit Nachbearbeitung). Zuschnitt
   wie in der Produktion: Polygon ausgeschnitten, aussen weiss, ohne Rand. Das Modell lernt also genau die Bilder,
   die es später sieht.
2. **Zeilentext:** Der von Hand geprüfte Eintragstext wird auf die gedruckten Zeilen verteilt. Ein Sprachmodell
   setzt nur Umbrüche und Trennstriche. Der Code prüft danach, dass kein Zeichen verändert wurde.
3. **Zuordnung:** Bildzeilen und Textzeilen werden monoton zugeordnet. Massstab ist die Ähnlichkeit mit der Lesung
   des Ausgangsmodells. Unsichere Zuordnungen und Kopfzeilen fallen weg.
4. **Handprüfung** in einem Prüfinterface: Zeilen mit Blitz, die Nachbarzeilen und eine Stichprobe.
5. **Aufteilung nach Seiten:** Beide Spalten einer Seite liegen immer in derselben Menge. 18 Seiten aus allen
   Jahrzehnten bilden die Testmenge und waren nie im Training.

Ergebnis: 17'654 Trainings- und 963 Validierungszeilen sowie 2'329 Testzeilen.

Zeichen in der Ausgabe:

| Zeichen | Bedeutung | Code |
|---|---|---|
| ⚡ | Telefonanschluss | U+26A1 |
| ①–⑪ | Stadtkreis | U+2460 ff. |
| ☞ ☜ | Zeiger | U+261E, U+261C |

Neu im Zeichensatz sind `⚡ ⑪ ☞ ☜ –`. Die übrigen Zeichen kannte das Ausgangsmodell schon.

### Training

- **Ausgang:** `latin_PP-OCRv5_mobile_rec` (SVTR-LCNet, CTC- und NRTR-Kopf).
- **Zeichensatz erweitern:** Der Zeichensatz wurde um 5 Zeichen erweitert. Die Ausgabeschichten beider Köpfe wurden
  dafür um neue Zeilen ergänzt (Gewichte = Mittelwert, Bias = Minimum), statt sie zu verwerfen. PaddleOCR verwirft
  Schichten mit anderer Form sonst stillschweigend, mit nur einer Warnung.
- **Patch für PaddleOCR v3.4.1:** Im Training mittelt das Rückgrat auf feste 40 Zeitschritte, das reicht für die
  langen Adressbuchzeilen nicht. Der Patch mittelt wie im Auswertemodus (`training/patches/`). Ohne Patch lernt das
  Modell nicht.
- **Einstellungen:** Zeilen bis 960 px breit, `max_text_length` 80, Lernrate 1e-4, 10 Epochen, Batch 16,
  Augmentierung `RecAug`. Das beste Modell stammt aus Epoche 6.
- **Hardware:** Hugging Face Jobs, `l4x1` (NVIDIA L4, 24 GB), Container
  `paddlepaddle/paddle:3.3.1-gpu-cuda12.6-cudnn9.5`, etwa 25 Zeilen/s.

Fallstricke im Container:
- OpenCV braucht die Variante `headless`.
- Die Bilder werden besser als ein Archiv geladen als 18'600 Einzeldateien (48 s statt 7 min).
- Batch 64 sprengt den Speicher.
- Die Validierung muss mit Batch 1 laufen, sonst scheitern sehr breite Zeilen.

## Messung

- **CER:** Levenshtein-Distanz geteilt durch die Zahl der Soll-Zeichen, summiert über alle Zeilen.
- **Normalisierung:** nur Unicode NFC und Leerraum. Gross/Klein, Satzzeichen und Symbole zählen voll.
- **Symbole:** Precision und Recall werden je Zeile über die Anzahl gezählt.

| Modell | CER | ohne Symbole | Zeilen fehlerfrei | ⚡ P / R | ①–⑳ P / R |
|---|---|---|---|---|---|
| Ausgangsmodell | 3,36 % | 2,53 % | 45,0 % | – / 0 % | 100 % / 65,2 % |
| kurzer Probelauf (4'000 Zeilen, 250 Schritte) | 1,28 % | 0,79 % | 66,7 % | – / 0 % | 100 % / 91,5 % |
| **Endmodell** | **0,25 %** | **0,23 %** | **92,9 %** | **99,5 % / 99,7 %** | **100 % / 99,7 %** |

Nach Zeitabschnitt (CER, ohne Normalisierung):

| | 1882–1899 | 1900–1924 | 1925–1949 | 1950–1957 |
|---|---|---|---|---|
| Ausgangsmodell | 2,9 % | 2,1 % | 5,0 % | 4,3 % |
| Endmodell | 0,1 % | 0,3 % | 0,3 % | 0,2 % |

Von 389 Blitzen im Test fehlt einer, zwei sind zu viel. Der kurze Probelauf zeigt: Neue Zeichen brauchen deutlich
mehr Schritte als der übrige Text.

**Vorbehalt:** Die Testzeilen sind zum grössten Teil automatisch abgeleitet. Von Hand geprüft sind 282 der 2'329
Testzeilen, darunter eine Stichprobe von 200 Blitz-Zeilen. In dieser Stichprobe war bei 196 Zeilen der Text richtig,
4 wurden korrigiert (2 %). Auf den 282 geprüften Zeilen:

| Modell | CER | ohne Symbole | Zeilen fehlerfrei | ⚡ P / R | ①–⑳ P / R |
|---|---|---|---|---|---|
| Ausgangsmodell | 7,09 % | 4,47 % | 5,3 % | – / 0 % | 100 % / 52,4 % |
| **Endmodell** | **0,45 %** | **0,36 %** | **88,3 %** | **100 % / 99,6 %** | **100 % / 99,3 %** |

Die geprüften Zeilen sind schwerer als der Durchschnitt, weil sie vor allem Blitz-Zeilen sind (244 Blitze). Ein
Teil der verbleibenden «Fehler» auf den ungeprüften Zeilen sind vermutlich Fehler der Ground Truth.

## Weg K: Granite-Layout und dieses Modell

Das Modell liest nur einzelne Zeilen. Für ganze Seiten braucht es ein Layout. Getestet wurde eine Variante mit
[Granite Docling V2 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b) (IBM, Apache 2.0, lokal mit
MLX in 8 bit). Granite erkennt Spalten, Einträge und Lesereihenfolge sehr gut. Es liest aber weder ⚡ noch 📞 und
lässt in dichten Spalten Text aus. Darum übernimmt Weg K von Granite nur die Struktur, den Text liefert Paddle
(`skripte/10_weg_k.py`):

1. Granite liest die ganze Seite. Seine Inhaltselemente, nach x gruppiert, ergeben die Spalten.
2. Granite liest jede Spalte und liefert die Einträge als Boxen in Lesereihenfolge.
3. Kraken findet die Zeilen, dieses Modell liest sie.
4. Jede Zeile kommt über ihre Mitte in eine Granite-Box. Der Text eines Eintrags sind die Paddle-Zeilen dieser Box.
5. **Reparatur an der Einrückung:** Einträge beginnen am Satzrand, Folgezeilen sind eingerückt (gemessen: ±6 px
   gegenüber über 40 px). Boxen mit mehreren Eintragsanfängen werden geteilt, eingerückte Bruchstücke an den
   vorherigen Eintrag gehängt.
6. **Prüfung:** Kommt der Paddle-Text eines Eintrags im Granite-Text der Spalte nicht vor, wird er markiert. Dann
   hat Granite ihn ausgelassen oder stark verlesen. Markiert wird auch, wenn Paddle unsicher ist oder eine Zeile in
   keiner Box liegt. Granite-Boxen ohne Zeile, die nur einen schon gelesenen Eintrag wiederholen, fallen weg.

**Befund:** Granites Boxen sitzen richtig, sein Text rutscht aber abschnittweise um eine oder mehrere Zeilen gegen die
eigenen Boxen. Ein Vergleich Box gegen Box schlägt darum falsch an. Verglichen wird deshalb gegen den Text der ganzen
Spalte.

Ergebnis auf drei Seiten, die weder im Training noch im Test waren (Scans von ZOP, Ergebnisse in `weg_k/`):

| Seite | Einträge | Zeilen | ⚡ | an der Einrückung repariert | markiert |
|---|---|---|---|---|---|
| 1912, S. 280 | 108 | 138 | 10 | 2 | 0 |
| 1933, S. 740 | 100 | 136 | 14 | 24 | 8 (Granite hat den Eintrag ausgelassen) |
| 1950, S. 335 | 116 | 145 | 46 | 7 | 0 |

- **Stichproben** gegen den Scan: Blitze, Kreisnummern und Wiederholungsstriche stimmen. 1933 sind einige Kreise als
  einfache Ziffern gedruckt («1 Rennweg 2»), und das Modell liest sie richtig so. Ein Lesefehler: «Wassenwerkstr.»
  statt «Wasserwerkstr.».
- Die Seiten sind nicht vollständig von Hand geprüft. Die Zahlen beschreiben das Verfahren, nicht seine Genauigkeit.
- **Tempo** auf einem Apple M5 (16 GB): Granite etwa 60–80 s für die Seite und 35–40 s je Spalte, Paddle etwa 9 s je
  Spalte. Granite macht also den grössten Teil der Rechenzeit aus. Wo ein klassisches Layout genügt, ist es sparsamer.

## Einsetzen in einer bestehenden Pipeline

```python
TextRecognition(model_name="latin_PP-OCRv5_mobile_rec", model_dir="modell/latin_PP-OCRv5_mobile_rec_blitz")
```

- Eingabe und Vorverarbeitung bleiben unverändert: RGB → BGR, eine Zeile je Bild.
- Der Sprachmodell-Aufruf für Symbole kann für 1882–1957 entfallen. Ab 1958 (📞) braucht es ihn vorerst weiter.
- Die Ausgabe enthält ⚡ direkt. Eine nachgelagerte Abbildung, die ⚡ erwartet, passt ohne Änderung.
- **Tempo:** auf der CPU (Apple M5) etwa 0,13 s je Zeile (36 Spalten mit 2'329 Zeilen in rund 6 min).

## Kosten

| Posten | USD |
|---|---|
| Vier Versuche zum Einrichten auf HF Jobs (Container, Speicher; einer nur Warteschlange, gratis) | 0,34 |
| Kurzer Probelauf | 0,06 |
| Endmodell (2 h 9 min L4) | 1,72 |
| **Rechenzeit Training total** | **2,12** |

Dazu kommen kleine Beträge für das Sprachmodell, das die Zeilenumbrüche setzte. Die Arbeitszeit ist nicht eingerechnet.

## Grenzen und nächste Schritte

- **📞 / ✆ (1958–1974):** erledigt mit ft2, siehe Nachtrag.
- **Zeiger ☞ ☜:** Im Training kommt praktisch keine Hand vor (die Ground Truth lässt sie meist weg, siehe Nachtrag).
  Das Modell kennt die Zeichen, liest sie aber nicht; an Zeilen mit Hand kann der erste Buchstabe fehlen.
- **Testmenge:** 2'047 Testzeilen sind noch nicht von Hand geprüft, 145 davon mit Blitz.
- **Veröffentlichung des Trainingssets** mit Datenblatt folgt.

## Nachtrag 23.12.2026: Hörer 📞 (ft2)

Von 1958 bis 1972 markiert das Adressbuch den Telefonanschluss mit einem Hörer (in der Ground Truth ✆, in der Ausgabe
📞 wie in der Pipeline des Projekts). Privateinträge tragen ihn meist allein am Zeilenende, ohne Nummer. Ab 1973 fehlt
er bei Privaten. Das Modell ft2 (`modell/latin_PP-OCRv5_mobile_rec_blitz_hoerer`) lernt ihn zusätzlich.

**Testanlage.** Bei ft1 lagen alle Testjahrgänge auch im Training, nur die Testseiten nicht. Für ft2 sind darum drei
**ganze Jahrgänge** zurückgehalten: 1960, 1966 und 1972. Dazu kommen die bisherigen Testseiten 1882–1957, damit ft1 und
ft2 direkt vergleichbar sind. Die Testmenge wurde vor dem Training festgelegt.

**Ground Truth für den Hörer.** Zeilen aus 1958–1974 wie oben abgeleitet. Zusätzlich hat ein Mensch 497 Zeilen am
Mobiltelefon geprüft, mit eingestreuten Kontrollen:
- Zeilen mit Hörer-Vorschlag, eine Zufallsstichprobe und die Testjahrgänge;
- Doppelungen, um die Wiederholgenauigkeit zu messen: 28 von 29 gleich beantwortet;
- Goldfallen mit absichtlich falschem Hörer: 26 von 30 beantworteten erkannt; alle verpassten Fallen waren
  «stimmt»-Antworten, also das bekannte Muster, einem Vorschlag zu folgen (Automation Bias).
- Aufwand: netto rund 2 h 20 min in sieben Blöcken über 13 Stunden, gemessen an den Zeitstempeln der Antworten
  (Pausen über 10 min nicht gezählt; mit 5 bzw. 20 min als Grenze 2 h 05 bzw. 2 h 45). Darin enthalten ist eine
  zweite Runde mit 24 Korrekturvorschlägen (7 min). Im Median 11 s je Zeile.

Darum wurden die Hörer-Entscheide zusätzlich mit zwei Sprachmodellen abgeglichen (GPT-6 Luna, Gemini 3.8 Flash).
8 Widersprüche wurden am Bild entschieden. Zeilen mit Zuschnittfehlern (zwei gedruckte Zeilen in einem Bild, grosse
Firmenschrift) fallen weg.

**Training.** Wie ft1: Start vom Ausgangsmodell, Zeichensatz um 📞 erweitert, 10 Epochen, Batch 16, Lernrate 1e-4,
bestes Modell aus Epoche 8. 25'917 Trainings- und 1'393 Validierungszeilen. Der Wiederholungsstrich am Zeilenanfang
ist einheitlich «—» (in der Ground Truth teils «–»). NVIDIA L4 auf Hugging Face Jobs, 3 h 11 min, **2,55 USD**.

**Ergebnis** (Kennzahlen in `auswertung/2026-12-23/`):

| Modell | Seiten 1882–1957: CER | fehlerfrei | ⚡ P / R | Jahrgänge 1960/66/72: CER | fehlerfrei | 📞 P / R |
|---|---|---|---|---|---|---|
| Ausgangsmodell | 3,36 % | 45,0 % | – / 0 % | 5,70 % | 16,1 % | – / 0 % |
| ft1 | 0,25 % | 92,9 % | 99,5 % / 99,7 % | 3,19 % | 40,8 % | – / 0 % |
| **ft2** | 0,28 % | 92,0 % | 99,5 % / 99,7 % | **0,21 %** | **95,1 %** | **99,3 % / 99,7 %** |

- Von 695 Hörern fehlen 2, 5 sind zu viel. Die 5 «zu viel» liegen alle in einer Spalte von 1972: Dort reicht der
  Zeilenausschnitt in die Nachbarspalte, deren gedruckter Hörer mit im Bild ist. Das ist ein Fehler des Zuschnitts,
  nicht des Modells. Einer der beiden fehlenden ist ein Ausschnitt über zwei Zeilen; echt übersehen ist 1 Hörer.
- Auf den alten Seiten ist ft2 minimal schlechter als ft1 (0,28 % gegen 0,25 %), fast nur bei Leerzeichen
  («Hottingerstr.36»). Der Blitz ist unverändert.
- Ohne das neue Zeichen liest selbst ft1 die Jahrgänge 1960–1972 schlecht (fehlerfrei 41 %): Der Hörer steht an fast
  jedem Privateintrag.

**Grenzen.**
- Von Hand geprüft sind in der Testmenge 371 Zeilen, der Rest ist automatisch abgeleitet.
- Ab 1973 tragen nur Firmen mit Nummer einen Hörer; 1973 und 1974 sind im Training, aber nicht getrennt gemessen.
- Zeigerhände ☞ ☜: Die Ground Truth lässt sie in den meisten Zeilen weg, obwohl sie gedruckt sind (13 von 14
  geprüften Zeilen «Siehe Inserat» 1883–1919). Sie folgen mit eigener Ground Truth in einem nächsten Lauf.

