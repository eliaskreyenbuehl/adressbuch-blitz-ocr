"""Schritt 1b: Spaltenbilder in voller Auflösung von ZOP (IIIF) für GT-Spalten mit halber Auflösung.

Anlass (30.11.2026): In der GT liegen 1961, 1964 und 1966–1974 nur in halber Auflösung vor (Spalten ~2200 px
hoch statt 4610 px). Kraken verschmilzt dort Zeilen, Paddle liest 47 % der Zeilen schlecht (Ähnlichkeit < 0.8,
volle Auflösung 3 %). ZOP (DSpace der ZB, Collection «Adressbücher») hat die Seiten in voller Auflösung über IIIF.

Vorgehen:
1. Jahrgang → ZOP-Item (DSpace-Suche, Titel «Adressbuch Stadt Zürich <jahr>») → IIIF-Manifest.
   `<page>` im GT-Namen ist laut GT-README die Seite im ZOP-Manifest: Canvas «Page <page>».
2. Ganze Seite in voller Auflösung holen (`/full/full/0/default.jpg`), unverändert ablegen.
3. Die GT-Spalte per Template Matching (OpenCV, mehrere Massstäbe) in der verkleinerten Seite suchen und den
   gefundenen Ausschnitt in voller Auflösung schneiden. Gütewert (normierte Korrelation) wird festgehalten.

Seit 03.12.2026 auch für Jahrgänge vor 1958 (Granite-Nulltest): Titelsuche in item_fuer_jahr() erweitert.

Netz: über 03_Resources/tools/netz (zop.zb.uzh.ch Takt ≥ 1 s, Cache für JSON). Bilder werden nicht gecacht, aber
nur geholt, wenn die Datei fehlt.

Ausgabe:  20_data/01b_zop_seiten/<jahr>_<page>.jpg           ganze Seite, unverändert (Rohdaten)
          20_data/01b_zop_spalten/<jahr>/<stem>.jpg           Spalte in voller Auflösung
          20_data/01b_zop_spalten/zuordnung.csv               stem, item, canvas, massstab, box, guete
Aufruf:   .venv/bin/python 10_scripts/01b_zop_vollaufloesung.py --halbe --limit 1
          .venv/bin/python 10_scripts/01b_zop_vollaufloesung.py --halbe
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJEKT.parents[1] / "03_Resources" / "tools"))
from netz import Netz  # noqa: E402

GT = PROJEKT / "20_data" / "01_gt_2026-11-17"
SEITEN = PROJEKT / "20_data" / "01b_zop_seiten"
SPALTEN = PROJEKT / "20_data" / "01b_zop_spalten"
ZOP = "https://zop.zb.uzh.ch/server/api"
COLLECTION = "9e5087c3-e5f8-4b76-a106-3b5fc830a0f7"


def halbe_spalten(von: int = 1958, bis: int = 1974, grenze: int = 4000) -> list[str]:
    """GT-Spalten, deren Bild niedriger als `grenze` px ist."""
    aus = []
    for jpg in sorted(GT.glob("*/*.jpg")):
        if von <= int(jpg.parent.name) <= bis and cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE).shape[0] < grenze:
            aus.append(jpg.stem)
    return aus


def item_fuer_jahr(netz: Netz, jahr: str) -> str:
    """ZOP-Item eines Jahrgangs. Zuerst exakter Titel «Adressbuch Stadt Zürich <jahr>» (1958–1974, wie bisher).

    Erweitert 03.12.2026 (Granite-Nulltest), rückwärtskompatibel: Ältere Jahrgänge heissen anders, z. B.
    «Adressbuch der Stadt Zürich und der Ausgemeinden für 1883», «… für 1906», «Adressbuch der Stadt Zürich 1954».
    Fehlt der exakte Titel, gilt ein Titel, der mit «Adressbuch» beginnt und das Jahr als eigene Zahl enthält,
    aber nur, wenn genau einer passt; sonst Abbruch mit der Liste."""
    r = netz.holen(f"{ZOP}/discover/search/objects", fach="zop",
                   params={"scope": COLLECTION, "dsoType": "ITEM", "query": jahr, "size": "20"})
    kandidaten = []
    for o in r["_embedded"]["searchResult"]["_embedded"]["objects"]:
        it = o["_embedded"]["indexableObject"]
        name = it["name"].strip()
        if name == f"Adressbuch Stadt Zürich {jahr}":
            return it["uuid"]
        if name.startswith("Adressbuch") and re.search(rf"(?<!\d){jahr}(?!\d)", name):
            kandidaten.append((name, it["uuid"]))
    if len(kandidaten) == 1:
        return kandidaten[0][1]
    raise SystemExit(f"Kein eindeutiges ZOP-Item für {jahr}: {kandidaten}")


def bild_dienst(netz: Netz, item: str, seite: int) -> tuple[str, int]:
    m = netz.holen(f"https://zop.zb.uzh.ch/server/iiif/{item}/manifest", fach="zop")
    canvases = m["sequences"][0]["canvases"]
    cv = canvases[seite - 1]
    if cv.get("label") != f"Page {seite}":
        raise SystemExit(f"Canvas {seite - 1} heisst {cv.get('label')!r}, erwartet 'Page {seite}'")
    return cv["images"][0]["resource"]["service"]["@id"], seite - 1


def finden(seite: np.ndarray, spalte: np.ndarray) -> tuple[float, tuple[int, int, int, int], float]:
    """Spalte (klein) in der Seite (gross) suchen. Gibt (massstab, box in Seitenpixeln, güte) zurück.

    Beide Bilder werden vorher binarisiert (Otsu) und leicht weichgezeichnet: GT und ZOP sind verschieden
    aufbereitet, Grauwerte passen schlecht (Güte 0.2–0.4, einmal 1964_0061_3 seitlich verschoben)."""
    def binar(im: np.ndarray) -> np.ndarray:
        b = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return cv2.GaussianBlur(b, (0, 0), 1.0)
    spalte = binar(spalte)
    h_sp = spalte.shape[0]
    bestes = (-1.0, 0.0, (0, 0))
    grob = np.arange(0.85, 1.001, 0.01) * h_sp / seite.shape[0]   # Spalte deckt 85–100 % der Seitenhöhe
    for runde in (grob, None):
        if runde is None:
            s0 = bestes[1]
            runde = np.arange(s0 - 0.01, s0 + 0.0101, 0.001)
        for s in runde:
            klein = binar(cv2.resize(seite, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
            if klein.shape[0] < spalte.shape[0] or klein.shape[1] < spalte.shape[1]:
                continue
            erg = cv2.matchTemplate(klein, spalte, cv2.TM_CCOEFF_NORMED)
            _, wert, _, ort = cv2.minMaxLoc(erg)
            if wert > bestes[0]:
                bestes = (wert, float(s), ort)
    wert, s, (x, y) = bestes
    box = (round(x / s), round(y / s), round((x + spalte.shape[1]) / s), round((y + spalte.shape[0]) / s))
    return s, box, wert


def verfeinern(seite: np.ndarray, spalte: np.ndarray, s: float, box: tuple, such: int = 120,
               rand: int = 20) -> tuple[tuple[int, int, int, int], int, int]:
    """Box über Tintenprofile nachjustieren (waagrecht und senkrecht je ±`such` px) und `rand` px zugeben.

    Anlass: 1964_0061_3 (wenig Text) lag nach dem Template Matching um ~40 px daneben."""
    x0, y0, x1, y1 = box
    gt = cv2.resize(spalte, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    tinte_gt = (255 - gt).astype(np.float32)
    H, W = seite.shape
    def profil_versatz(achse: int) -> int:
        a0, a1 = (x0, x1) if achse == 1 else (y0, y1)
        lo, hi = max(0, a0 - such), min(W if achse == 1 else H, a1 + such)
        bereich = seite[y0:y1, lo:hi] if achse == 1 else seite[lo:hi, x0:x1]
        p_seite = (255 - bereich).astype(np.float32).sum(axis=0 if achse == 1 else 1)
        p_gt = tinte_gt.sum(axis=0 if achse == 1 else 1)
        n = min(len(p_gt), bereich.shape[1 if achse == 1 else 0])
        p_gt = p_gt[:n]
        erg = cv2.matchTemplate(p_seite.reshape(1, -1), p_gt.reshape(1, -1), cv2.TM_CCOEFF_NORMED)[0]
        return int(np.argmax(erg)) + lo - a0
    dx = profil_versatz(1)
    x0, x1 = x0 + dx, x1 + dx
    dy = profil_versatz(0)
    y0, y1 = y0 + dy, y1 + dy
    return (max(0, x0 - rand), max(0, y0 - rand), min(W, x1 + rand), min(H, y1 + rand)), dx, dy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--halbe", action="store_true", help="alle GT-Spalten 1958–1974 mit halber Auflösung")
    ap.add_argument("--limit", type=int, help="höchstens so viele Seiten")
    args = ap.parse_args()
    stems = args.stems or (halbe_spalten() if args.halbe else [])
    if not stems:
        raise SystemExit("--stems oder --halbe angeben")

    netz = Netz(cache=PROJEKT / "20_data" / "cache", zweck="Blitz; Adressbuch-Scans für OCR-Ground-Truth")
    SEITEN.mkdir(parents=True, exist_ok=True)
    nach_seite: dict[str, list[str]] = {}
    for s in stems:
        nach_seite.setdefault(s.rsplit("_", 1)[0], []).append(s)
    seiten = sorted(nach_seite)[: args.limit] if args.limit else sorted(nach_seite)

    zuordnung = SPALTEN / "zuordnung.csv"
    SPALTEN.mkdir(parents=True, exist_ok=True)
    alt = {}
    if zuordnung.exists():
        with zuordnung.open(encoding="utf-8") as f:
            alt = {r["stem"]: r for r in csv.DictReader(f)}
    items: dict[str, str] = {}

    for i, seite_id in enumerate(seiten, 1):
        jahr, seite = seite_id.split("_")
        roh = SEITEN / f"{seite_id}.jpg"
        if jahr not in items:
            items[jahr] = item_fuer_jahr(netz, jahr)
        dienst, canvas = bild_dienst(netz, items[jahr], int(seite))
        if not roh.exists():
            daten = netz.holen(f"{dienst}/full/full/0/default.jpg", fach="zop", art="bytes")
            roh.write_bytes(daten)
        gross = cv2.imread(str(roh), cv2.IMREAD_GRAYSCALE)
        farbig = cv2.imread(str(roh))
        for stem in nach_seite[seite_id]:
            ziel = SPALTEN / jahr / f"{stem}.jpg"
            klein = cv2.imread(str(GT / jahr / f"{stem}.jpg"), cv2.IMREAD_GRAYSCALE)
            s, box, wert = finden(gross, klein)
            box, dx, dy = verfeinern(gross, klein, s, box)
            ziel.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ziel), farbig[box[1]:box[3], box[0]:box[2]], [cv2.IMWRITE_JPEG_QUALITY, 95])
            alt[stem] = {"stem": stem, "item": items[jahr], "canvas": canvas, "massstab": f"{s:.4f}",
                         "box": " ".join(map(str, box)), "guete": f"{wert:.3f}", "dx": dx, "dy": dy,
                         "seite_px": f"{gross.shape[1]}x{gross.shape[0]}"}
            warnung = "  ← tief, prüfen" if wert < 0.5 else ""
            print(f"[{i}/{len(seiten)}] {stem}: Massstab {s:.3f}, Box {box} (Profil dx {dx}, dy {dy}), Güte {wert:.3f}{warnung}", flush=True)
        with zuordnung.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["stem", "item", "canvas", "massstab", "box", "guete", "dx", "dy", "seite_px"])
            w.writeheader()
            w.writerows(alt[k] for k in sorted(alt))
    print(netz.bericht())


if __name__ == "__main__":
    sys.exit(main())
