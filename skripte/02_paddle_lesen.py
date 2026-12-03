"""Schritt 2: Zeilenbilder mit dem unveränderten Paddle-Modell lesen (Anker für den Abgleich, Ausgangsmessung).

Plan: ../00_grundlagen/Plan_Zeilen-GT_2026-11-29.md, Schritt 2.

Eingabe:  20_data/02_zeilen/<jahr>/<stem>.lines.json und die Zeilenbilder daneben (aus 01_zeilen_finden.py)
Ausgabe:  20_data/02_zeilen/<jahr>/<stem>.paddle.json   {zeilen-id: {text, score}}

Methode wie der Pipeline des Adressbuchprojekts (optical-character-recognition d18a73c, src/pipeline_ocr/paddle.py):
`paddleocr.TextRecognition(model_name="latin_PP-OCRv5_mobile_rec")`, CPU, Bild als BGR-Array, batch_size 1.
Versionen aus dem uv.lock des Adressbuchprojekts: paddleocr 3.4.1, paddlepaddle 3.3.1 (Python 3.12, weil es für 3.14 keine Pakete gibt).

Umgebung: .venv (Python 3.12).
Aufruf:   .venv/bin/python 10_scripts/02_paddle_lesen.py --limit 1
          .venv/bin/python 10_scripts/02_paddle_lesen.py --stems 1957_1074_1
          .venv/bin/python 10_scripts/02_paddle_lesen.py --modell-ordner <ordner>  (später: feinabgestimmtes Modell)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJEKT = Path(__file__).resolve().parents[1]
ZEILEN = PROJEKT / "20_data" / "02_zeilen"
MODELL = "latin_PP-OCRv5_mobile_rec"


def modell_laden(modell_ordner: str | None):
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import TextRecognition

    return TextRecognition(model_name=MODELL, model_dir=modell_ordner, device="cpu", cpu_threads=8)


def lesen(modell, pfad: Path) -> tuple[str, float]:
    """Wie transcribe_line der Adressbuch-Pipeline (paddle.py): RGB -> BGR, ein Ergebnis je Bild."""
    bgr = np.asarray(Image.open(pfad).convert("RGB"))[:, :, ::-1].copy()
    ergebnis = list(modell.predict(input=bgr, batch_size=1))
    if len(ergebnis) != 1:
        raise ValueError(f"{pfad.name}: {len(ergebnis)} Ergebnisse statt 1")
    return ergebnis[0]["rec_text"].strip(), round(float(ergebnis[0]["rec_score"]), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--modell-ordner", help="feinabgestimmtes Modell statt des Standardmodells")
    ap.add_argument("--kennung", default="paddle", help="Dateiendung der Ausgabe, z. B. paddle-ft1")
    ap.add_argument("--neu", action="store_true")
    args = ap.parse_args()

    dateien = sorted(ZEILEN.glob("*/*.lines.json"))
    if args.stems:
        dateien = [d for d in dateien if d.name.removesuffix(".lines.json") in set(args.stems)]
    if args.limit:
        dateien = dateien[: args.limit]
    modell = modell_laden(args.modell_ordner)
    for i, datei in enumerate(dateien, 1):
        stem = datei.name.removesuffix(".lines.json")
        ziel = datei.with_name(f"{stem}.{args.kennung}.json")
        if ziel.exists() and not args.neu:
            continue
        spalte = json.loads(datei.read_text(encoding="utf-8"))
        start = time.time()
        ergebnis = {}
        for z in spalte["zeilen"]:
            text, score = lesen(modell, datei.parent / z["bild"])
            ergebnis[z["id"]] = {"text": text, "score": score}
        daten = {"spalte": stem, "modell": args.modell_ordner or MODELL, "sekunden": round(time.time() - start, 1),
                 "zeilen": ergebnis}
        ziel.write_text(json.dumps(daten, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{i}/{len(dateien)}] {stem}: {len(ergebnis)} Zeilen, {daten['sekunden']} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
