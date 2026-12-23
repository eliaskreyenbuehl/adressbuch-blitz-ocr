# Adressbuch-Blitz-OCR

Ein feinabgestimmtes PaddleOCR-Zeilenmodell für die **Adressbücher der Stadt Zürich (1882–1974)**. Es liest die
Zeichen für den Telefonanschluss selbst: den **Blitz ⚡** (bis 1957) und den **Hörer 📞** (1958–1972), dazu die
Kreisnummern ①–⑪.

**Neu (23.12.2026):** Modell `latin_PP-OCRv5_mobile_rec_blitz_hoerer` mit Hörer 📞. Das ältere Modell
`latin_PP-OCRv5_mobile_rec_blitz` (nur ⚡) bleibt im Repo.

Ein Side Project zum Adressbuch-Projekt des **ZB Lab** der Zentralbibliothek Zürich.

*English summary: a fine-tuned `latin_PP-OCRv5_mobile_rec` text-line model for the Zurich city directories
(1882–1974). It recognises the telephone symbols ⚡ (lightning, to 1957) and 📞 (receiver, 1958–1972) and circled
district numbers directly, so a pipeline no longer needs a separate LLM call per line to find them. On three whole
volumes held out from training (1960, 1966, 1972) CER drops from 5.70 % to 0.21 %, 📞 F1 99.5 %; on held-out pages
1882–1957 CER 0.28 %, ⚡ F1 99.6 %. Apache-2.0.*

## Warum

PaddleOCR liest den Text der Adressbücher gut, kennt aber das Zeichen ⚡ nicht. Bisher war darum für jede Zeile ein
zusätzlicher Aufruf eines grossen Sprachmodells nötig, nur um die Symbole zu finden. Dieses Modell liest die Symbole
im selben Durchgang. Das spart die Aufrufe, deren Kosten, Strom und CO₂.

## Ergebnis

Gemessen auf Zeilen, die nie im Training waren, in zwei Teilen:

- **A:** 18 zurückgehaltene Seiten 1882–1957 (2'329 Zeilen, 389 ⚡);
- **B:** drei ganze zurückgehaltene Jahrgänge 1960, 1966 und 1972 (6 Seiten, 1'754 Zeilen, 695 📞). Aus diesen
  Jahrgängen war keine Seite im Training.

| Modell | A: CER | A: fehlerfrei | ⚡ F1 | B: CER | B: fehlerfrei | 📞 Precision | 📞 Recall |
|---|---|---|---|---|---|---|---|
| `latin_PP-OCRv5_mobile_rec` (Ausgang) | 3,36 % | 45,0 % | 0 % | 5,70 % | 16,1 % | – | 0 % |
| `…_blitz` (ft1, 3.12.2026) | **0,25 %** | **92,9 %** | 99,6 % | 3,19 % | 40,8 % | – | 0 % |
| **`…_blitz_hoerer`** (ft2, 23.12.2026) | 0,28 % | 92,0 % | **99,6 %** | **0,21 %** | **95,1 %** | **99,3 %** | **99,7 %** |

Einzelheiten, Grenzen und Kosten: [BERICHT.md](BERICHT.md).

## Einsetzen

Das Modell ersetzt `latin_PP-OCRv5_mobile_rec` direkt (gleiche Architektur, gleicher Modellname, erweiterter
Zeichensatz). Getestet mit `paddleocr` 3.4.1 und `paddlepaddle` 3.3.1.

```python
from paddleocr import TextRecognition

modell = TextRecognition(model_name="latin_PP-OCRv5_mobile_rec",
                         model_dir="modell/latin_PP-OCRv5_mobile_rec_blitz_hoerer")
for r in modell.predict(input="zeile.png", batch_size=1):
    print(r["rec_text"], r["rec_score"])      # z. B. «⚡ Müller, Ernst, Kaufmann, ⑦ Seefeldstr. 46.»
```

Eingabe sind **einzelne Textzeilen** (Polygon ausgeschnitten, aussen weiss, ohne Rand), wie sie ein Zeilenfinder
wie Kraken liefert. Ganze Seiten liest das Modell nicht.

## Inhalt

| Ordner | Inhalt |
|---|---|
| `modell/` | Inferenzmodelle (PaddlePaddle, je 7,6 MB): `…_blitz_hoerer` (aktuell), `…_blitz` (ft1) |
| `training/` | Vorbereitung (Zeichensatz erweitern, Startgewichte, Konfiguration), Job-Skript für Hugging Face Jobs, Patch für PaddleOCR v3.4.1 |
| `skripte/` | Lesen (`02`), Messen (`07`), Seiten von ZOP holen (`01b`), Granite-Hilfen (`09`), Weg K (`10`) |
| `auswertung/` | Kennzahlen der Messung: ft1 (Dezember), `2026-12-23/` Ausgang, ft1 und ft2 auf der erweiterten Testmenge |
| `weg_k/` | Beispiel: drei ganze Seiten mit Granite-Layout und diesem Modell gelesen |

Die Skripte stammen aus dem Arbeitsprojekt und tragen dessen Pfade und Verweise auf interne Pläne. Sie zeigen,
wie gemessen und trainiert wurde; sie laufen nicht ohne Anpassung.

## Daten

Trainiert auf rund 27'300 Zeilen aus der Ground Truth des Adressbuch-Projekts (Spalten 1882–1974, ohne die
Testseiten und die Testjahrgänge 1960, 1966, 1972), von Seite zu Zeile umgebrochen und teilweise von Hand geprüft. Das Trainingsset wird später separat veröffentlicht, mit
Datenblatt, Anleitung und ausgewiesenen Rechenkosten. Die Scans stammen von
[ZOP](https://zop.zb.uzh.ch/) (Zentralbibliothek Zürich).

## Lizenz

Apache License 2.0, wie das Ausgangsmodell
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR).
