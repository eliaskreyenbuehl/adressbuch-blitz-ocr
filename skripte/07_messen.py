"""Schritt 8: Messung auf der Prüfmenge: CER und Blitz-Precision/Recall, Basismodell gegen feinabgestimmte Modelle.

Plan: ../00_grundlagen/Plan_Blitz-Finetuning_2026-11-27.md (Messung), Zeilen-GT aus 06.

Eingabe:  20_data/04_training/zeilen.jsonl (menge = test), Lesungen aus 02 je Spalte
          20_data/02_zeilen/<jahr>/<stem>.<kennung>.json (Standard «paddle» = latin_PP-OCRv5_mobile_rec)
Ausgabe:  30_evaluation/messung_<kennung>.json  (Kennzahlen, je Zeile Soll/Ist) und Zusammenfassung auf stdout

Kennzahlen:
- **CER** = Summe der Levenshtein-Distanzen / Summe der Soll-Längen (Zeichen), über alle Testzeilen (Mikromittel).
  Normalisierung (dokumentiert, für alle Modelle gleich): Unicode NFC, Leerraum zu einem Leerzeichen, Ränder weg.
  Sonst nichts: Gross/Klein, Satzzeichen, Striche und Symbole zählen voll.
  Varianten: «CER ohne Symbole» (⚡ 📞 ①–⑳ entfernt, auch in der Lesung) zeigt die reine Textqualität.
  Vorläufig eigene Rechnung mit rapidfuzz; mit naegeli `aep_eval/cer.py` abgleichen, sobald es in
  03_Resources/tools liegt (Projektregel «CER nicht neu erfinden»).
- **Blitz** je Zeile über Anzahlen: TP = min(Soll, Ist), FP = max(0, Ist − Soll), FN = max(0, Soll − Ist).
  Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1. Ebenso für 📞 und die Kreisnummern ①–⑳ (Etappe 2).
- **Review-Status:** Kennzahlen gesamt und nur auf von Hand geprüften Zeilen (Fehler der automatischen GT
  schätzt die Stichprobe test-blitz).
- **Verwechsler:** Was liest das Modell an der Stelle des Blitzes? (erstes Zeichen der Lesung bei Blitz am
  Zeilenanfang), zeigt, was der Pipeline des Adressbuchprojekts heute ohne GPT bekäme.

Aufruf:   .venv/bin/python 10_scripts/07_messen.py                      (Ausgangsmessung, Basismodell)
          .venv/bin/python 10_scripts/07_messen.py --kennung paddle-ft1  (nach dem Training, gleiche Testzeilen)
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

PROJEKT = Path(__file__).resolve().parents[1]
DATEN = PROJEKT / "20_data"
KREIS = "".join(chr(c) for c in range(0x2460, 0x2474))
SYMBOLE = {"blitz": "⚡", "hoerer": "📞", "kreis": KREIS}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def ohne_symbole(t: str) -> str:
    return norm("".join(c for c in t if c not in "⚡📞" + KREIS))


def zaehlen(soll: str, ist: str, zeichen: str) -> tuple[int, int, int]:
    s = sum(soll.count(c) for c in zeichen)
    i = sum(ist.count(c) for c in zeichen)
    return min(s, i), max(0, i - s), max(0, s - i)


def kennzahlen(zeilen: list[dict]) -> dict:
    erg = {"zeilen": len(zeilen)}
    soll_len = sum(len(z["soll"]) for z in zeilen)
    erg["cer"] = round(sum(Levenshtein.distance(z["soll"], z["ist"]) for z in zeilen) / max(soll_len, 1), 4)
    s2 = [(ohne_symbole(z["soll"]), ohne_symbole(z["ist"])) for z in zeilen]
    erg["cer_ohne_symbole"] = round(sum(Levenshtein.distance(a, b) for a, b in s2) / max(sum(len(a) for a, _ in s2), 1), 4)
    erg["zeilen_fehlerfrei"] = round(sum(z["soll"] == z["ist"] for z in zeilen) / max(len(zeilen), 1), 4)
    for name, zeichen in SYMBOLE.items():
        tp = fp = fn = 0
        for z in zeilen:
            a, b, c = zaehlen(z["soll"], z["ist"], zeichen)
            tp, fp, fn = tp + a, fp + b, fn + c
        if tp + fn == 0 and fp == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        erg[name] = {"soll": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
                     "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    return erg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kennung", default="paddle", help="Endung der Lesungen aus 02, z. B. paddle-ft1")
    ap.add_argument("--menge", default="test")
    args = ap.parse_args()

    lesungen: dict[str, dict] = {}
    zeilen = []
    for zeile in (DATEN / "04_training" / "zeilen.jsonl").open(encoding="utf-8"):
        z = json.loads(zeile)
        if z["menge"] != args.menge:
            continue
        if z["spalte"] not in lesungen:
            pfad = DATEN / "02_zeilen" / str(z["jahr"]) / f"{z['spalte']}.{args.kennung}.json"
            if not pfad.exists():
                raise SystemExit(f"Lesung fehlt: {pfad.relative_to(PROJEKT)} (zuerst 02 mit --kennung laufen lassen)")
            lesungen[z["spalte"]] = json.loads(pfad.read_text(encoding="utf-8"))["zeilen"]
        ist = lesungen[z["spalte"]].get(z["zeile"], {}).get("text", "")
        zeilen.append({"id": f"{z['spalte']}_{z['zeile']}", "jahr": z["jahr"], "review": z["review"],
                       "soll": norm(z["text"]), "ist": norm(ist)})

    gesamt = kennzahlen(zeilen)
    geprueft = kennzahlen([z for z in zeilen if z["review"] != "auto"])
    verwechsler = Counter()
    for z in zeilen:
        if z["soll"].startswith("⚡") and not z["ist"].startswith("⚡"):
            # Was ist dem Blitz (Stelle 0 im Soll) in der Lesung zugeordnet? Über die Editier-Operationen.
            gelesen = "(nichts)"
            for op in Levenshtein.opcodes(z["soll"], z["ist"]):
                if op.src_start == 0 and op.src_end > 0:
                    if op.tag == "replace":
                        gelesen = z["ist"][op.dest_start:op.dest_start + 1]
                    elif op.tag == "equal":
                        gelesen = "(gleich?)"
                    break
            verwechsler[gelesen] += 1

    ziel = PROJEKT / "30_evaluation" / f"messung_{args.kennung}.json"
    ziel.write_text(json.dumps({"kennung": args.kennung, "menge": args.menge, "gesamt": gesamt,
                                "nur_geprueft": geprueft, "verwechsler_blitz": verwechsler.most_common(20),
                                "zeilen": zeilen}, ensure_ascii=False, indent=1), encoding="utf-8")
    for titel, k in (("gesamt", gesamt), ("nur von Hand geprüft", geprueft)):
        print(f"{titel}: {k['zeilen']} Zeilen, CER {100 * k['cer']:.2f} %, ohne Symbole {100 * k['cer_ohne_symbole']:.2f} %,"
              f" fehlerfreie Zeilen {100 * k['zeilen_fehlerfrei']:.1f} %")
        for name in SYMBOLE:
            if name in k:
                s = k[name]
                print(f"   {name:<7} Soll {s['soll']:>5}  P {100 * s['precision']:5.1f} %  R {100 * s['recall']:5.1f} %"
                      f"  F1 {100 * s['f1']:5.1f} %")
    print("Statt ⚡ am Zeilenanfang gelesen:", ", ".join(f"«{v}» {n}" for v, n in verwechsler.most_common(10)))
    print(f"→ {ziel.relative_to(PROJEKT)}")


if __name__ == "__main__":
    sys.exit(main())
