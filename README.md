# Adressbuch-Blitz-OCR

Ein feinabgestimmtes PaddleOCR-Zeilenmodell für die **Adressbücher der Stadt Zürich (1882–1957)**. Es liest das
Blitz-Zeichen **⚡** selbst, mit dem die Bücher einen Telefonanschluss markieren, dazu die Kreisnummern ①–⑪ und
die Zeiger ☞ ☜.

Ein Side Project zum Adressbuch-Projekt des **ZB Lab** der Zentralbibliothek Zürich.

*English summary: a fine-tuned `latin_PP-OCRv5_mobile_rec` text-line model for the Zurich city directories
(1882–1957). It recognises the lightning symbol ⚡ (telephone subscriber) and circled district numbers directly, so
a pipeline no longer needs a separate LLM call per line to find them. CER on held-out pages drops from 3.37 % to
0.26 %; ⚡ precision 99.5 %, recall 99.7 %. Apache-2.0.*

## Warum

PaddleOCR liest den Text der Adressbücher gut, kennt aber das Zeichen ⚡ nicht. Bisher war darum für jede Zeile ein
zusätzlicher Aufruf eines grossen Sprachmodells nötig, nur um die Symbole zu finden. Dieses Modell liest die Symbole
im selben Durchgang. Das spart die Aufrufe, deren Kosten, Strom und CO₂.

## Ergebnis

Gemessen auf 36 zurückgehaltenen Spalten (18 Seiten, 2'329 Zeilen, 1882–1957), die nie im Training waren:

| Modell | CER | CER ohne Symbole | Zeilen fehlerfrei | ⚡ Precision | ⚡ Recall | ①–⑳ Recall |
|---|---|---|---|---|---|---|
| `latin_PP-OCRv5_mobile_rec` (Ausgang) | 3,37 % | 2,54 % | 45,0 % | – | 0 % | 65,2 % |
| **dieses Modell** | **0,26 %** | **0,24 %** | **92,7 %** | **99,5 %** | **99,7 %** | **99,7 %** |

Einzelheiten, Grenzen und Kosten: [BERICHT.md](BERICHT.md).

## Einsetzen

Das Modell ersetzt `latin_PP-OCRv5_mobile_rec` direkt (gleiche Architektur, gleicher Modellname, erweiterter
Zeichensatz). Getestet mit `paddleocr` 3.4.1 und `paddlepaddle` 3.3.1.

```python
from paddleocr import TextRecognition

modell = TextRecognition(model_name="latin_PP-OCRv5_mobile_rec",
                         model_dir="modell/latin_PP-OCRv5_mobile_rec_blitz")
for r in modell.predict(input="zeile.png", batch_size=1):
    print(r["rec_text"], r["rec_score"])      # z. B. «⚡ Müller, Ernst, Kaufmann, ⑦ Seefeldstr. 46.»
```

Eingabe sind **einzelne Textzeilen** (Polygon ausgeschnitten, aussen weiss, ohne Rand), wie sie ein Zeilenfinder
wie Kraken liefert. Ganze Seiten liest das Modell nicht.

## Inhalt

| Ordner | Inhalt |
|---|---|
| `modell/` | Inferenzmodell (PaddlePaddle, 7,6 MB) |
| `training/` | Vorbereitung (Zeichensatz erweitern, Startgewichte, Konfiguration), Job-Skript für Hugging Face Jobs, Patch für PaddleOCR v3.4.1 |
| `skripte/` | Lesen (`02`), Messen (`07`), Seiten von ZOP holen (`01b`), Granite-Hilfen (`09`), Weg K (`10`) |
| `auswertung/` | Kennzahlen der Messung (Ausgangsmodell, kurzer Lauf, Endmodell) |
| `weg_k/` | Beispiel: drei ganze Seiten mit Granite-Layout und diesem Modell gelesen |

Die Skripte stammen aus dem Arbeitsprojekt und tragen dessen Pfade und Verweise auf interne Pläne. Sie zeigen,
wie gemessen und trainiert wurde; sie laufen nicht ohne Anpassung.

## Daten

Trainiert auf rund 18'600 Zeilen aus der Ground Truth des Adressbuch-Projekts (Spalten 1882–1957), von Seite zu
Zeile umgebrochen und teilweise von Hand geprüft. Das Trainingsset wird später separat veröffentlicht, mit
Datenblatt, Anleitung und ausgewiesenen Rechenkosten. Die Scans stammen von
[ZOP](https://zop.zb.uzh.ch/) (Zentralbibliothek Zürich).

## Lizenz

Apache License 2.0, wie das Ausgangsmodell
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR).
