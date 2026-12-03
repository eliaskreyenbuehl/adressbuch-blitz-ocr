"""Schritt 10: Weg K an ganzen ZOP-Seiten: Granite liefert Layout und Einträge, Paddle-ft1 liest die Zeilen.

Plan: ../00_grundlagen/Plan_Granite-Docling-Finetuning_2026-12-03.md («Zwei Wege», K, und Nachtrag «Auslassungen
erkennen»). Demo 03.12.2026: 3 Adressbuchseiten von ZOP holen und mit Weg K verarbeiten.

Teilschritte (je in der Umgebung, die das Modell braucht):
  holen      .venv          Seite von ZOP (IIIF, volle Auflösung) über netz (Takt ≥ 1 s), unverändert ablegen
  layout     .venv-granite  Granite Docling V2 2B (MLX 8 bit, Prompt `<doclang>`) auf der ganzen Seite → Spalten
                            (Inhaltselemente nach x gruppiert); dann Granite je Spalte → Einträge mit Box
  zeilen     .venv-kraken   Zeilen je Spalte wie in 01_zeilen_finden.py (Kraken BLLA, crop_line Rand 0)
  lesen      .venv          Paddle-ft1 (50_training/hf_ergebnisse/ergebnisse/ft1/inference) liest jede Zeile
  zusammen   .venv          Zeilen über ihre Mitte den Granite-Boxen zuordnen, Text = Paddle-Zeilen; Prüfung je Box

Prüfung je Box (Flags, Text wird nie verändert). Befund 03.12.2026: Granites Boxen sitzen richtig, sein Text rutscht
aber abschnittweise um eine oder mehrere Zeilen gegen die eigenen Boxen. Darum wird nicht Box gegen Box verglichen:
Reparatur an der Einrückung (Einträge beginnen am Satzrand, Folgezeilen sind eingerückt), als «hinweise»:
  geteilt            Granite-Box mit mehreren Eintragsanfängen wird an jedem Anfang geteilt
  angehaengt         Box, die eingerückt beginnt (Bruchstück), wird an den vorherigen Eintrag gehängt
Markierungen («flags»):
  granite_fehlt      Paddle-Text der Box kommt im Granite-Text der ganzen Spalte nicht vor (partial_ratio < 80):
                     Granite hat ihn ausgelassen oder stark verlesen. Für Weg K nur ein Hinweis, Text kommt von Paddle
  paddle_unsicher    mindestens eine Zeile mit Paddle-Konfidenz < 0.8
  ohne_box           Kraken-Zeilen, die in keiner Granite-Box liegen (eigener Block)
  ohne_zeile         Granite-Box ohne Kraken-Zeile (Granite-Text wird behalten)

Eingabe:  --seiten 1912_0280 1933_0740 1950_0335   (<jahr>_<seite im ZOP-Manifest>)
Ausgabe:  20_data/01c_weg_k_seiten/<seite>.jpg                  Seite von ZOP (Rohdaten, unverändert)
          30_evaluation/weg_k/<seite>/granite_seite.xml, spalte_<n>.jpg, spalte_<n>.xml, zeilen_<n>.json, img/
          30_evaluation/weg_k/<seite>/ergebnis.json, ergebnis.md, overlay.jpg
Aufruf:   .venv/bin/python 10_scripts/10_weg_k.py holen --seiten …
          .venv-granite/bin/python 10_scripts/10_weg_k.py layout --seiten …
          .venv-kraken/bin/python 10_scripts/10_weg_k.py zeilen --seiten …
          .venv/bin/python 10_scripts/10_weg_k.py lesen --seiten …
          .venv/bin/python 10_scripts/10_weg_k.py zusammen --seiten …
"""
import argparse
import difflib
import json
import sys
import time
from importlib import import_module
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
SEITEN = PROJEKT / "20_data" / "01c_weg_k_seiten"
AUS = PROJEKT / "30_evaluation" / "weg_k"
FT1 = PROJEKT / "50_training" / "hf_ergebnisse" / "ergebnisse" / "ft1" / "inference"
RAND_PX = 15          # Rand um die Spalte (px), damit ein Blitz am linken Rand nicht abgeschnitten wird
EINZUG = 25           # px: Zeile beginnt näher am Satzrand → Eintragsanfang, sonst Folgezeile (gemessen: ±6 / >40 px)
AEHNLICH = 0.8
SCORE = 0.8


def holen(seiten: list[str]) -> None:
    zop = import_module("01b_zop_vollaufloesung")
    from netz import Netz
    netz = Netz(cache=PROJEKT / "20_data" / "cache", zweck="Blitz; Adressbuch-Scans, Demo Weg K")
    SEITEN.mkdir(parents=True, exist_ok=True)
    for s in seiten:
        jahr, nr = s.split("_")
        ziel = SEITEN / f"{s}.jpg"
        item = zop.item_fuer_jahr(netz, jahr)
        dienst, canvas = zop.bild_dienst(netz, item, int(nr))
        if not ziel.exists():
            ziel.write_bytes(netz.holen(f"{dienst}/full/full/0/default.jpg", fach="zop", art="bytes"))
        (AUS / s).mkdir(parents=True, exist_ok=True)
        (AUS / s / "quelle.json").write_text(json.dumps(
            {"seite": s, "zop_item": item, "canvas": canvas, "iiif": dienst,
             "manifest": f"https://zop.zb.uzh.ch/server/iiif/{item}/manifest"}, indent=1), encoding="utf-8")
        print(f"{s}: {ziel.stat().st_size // 1024} kB, Item {item}, Canvas {canvas}", flush=True)
    print(netz.bericht())


def spalten_aus_granite(el: list[dict], w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Inhaltselemente (Box 0–511) nach x-Überlappung gruppieren; jede Gruppe = eine Spalte (Box in Seitenpixeln)."""
    boxen = sorted([e["box"] for e in el if len(e["box"]) == 4], key=lambda b: b[0])
    gruppen: list[list[int]] = []
    for b in boxen:
        for g in gruppen:
            ueber = min(g[2], b[2]) - max(g[0], b[0])
            if ueber > 0.5 * min(g[2] - g[0], b[2] - b[0]):
                g[:] = [min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])]
                break
        else:
            gruppen.append(list(b))
    # schmale Gruppen (einzelne Randelemente) verwerfen, nach x sortieren
    gruppen = [g for g in gruppen if g[2] - g[0] > 60 and g[3] - g[1] > 100]
    sx, sy = w / 512, h / 512
    return [(max(0, int(g[0] * sx) - RAND_PX), max(0, int(g[1] * sy) - RAND_PX),
             min(w, int(g[2] * sx) + RAND_PX), min(h, int(g[3] * sy) + RAND_PX)) for g in sorted(gruppen)]


def layout(seiten: list[str]) -> None:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image
    g = import_module("09_granite_nulltest")
    model, processor = load(str(g.MODELL))
    prompt = apply_chat_template(processor, model.config, g.PROMPT, num_images=1)

    def lies(bild: Path, ziel: Path) -> str:
        if ziel.exists():
            return ziel.read_text(encoding="utf-8")
        t = time.time()
        erg = generate(model, processor, prompt, image=[str(bild)], max_tokens=g.MAX_TOKENS, temperature=0.0,
                       verbose=False)
        ziel.write_text(erg.text, encoding="utf-8")
        print(f"  {ziel.name}: {time.time() - t:.0f} s, {erg.generation_tokens} Tokens", flush=True)
        return erg.text

    for s in seiten:
        d = AUS / s
        bild = SEITEN / f"{s}.jpg"
        im = Image.open(bild)
        el = g.inhalt(g.elemente(lies(bild, d / "granite_seite.xml")))
        spalten = spalten_aus_granite(el, *im.size)
        print(f"{s}: {len(el)} Elemente auf der Seite → {len(spalten)} Spalten {spalten}", flush=True)
        (d / "spalten.json").write_text(json.dumps(spalten), encoding="utf-8")
        for n, box in enumerate(spalten, 1):
            p = d / f"spalte_{n}.jpg"
            if not p.exists():
                im.crop(box).save(p, quality=95)
            lies(p, d / f"spalte_{n}.xml")


def zeilen(seiten: list[str]) -> None:
    from PIL import Image
    from pipeline_textlines.detector import Detector, Settings, polygon_bounds
    crop_line = import_module("01_zeilen_finden").crop_line
    det = Detector(Settings())
    for s in seiten:
        d = AUS / s
        for p in sorted(d.glob("spalte_*.jpg")):
            ziel = d / f"zeilen_{p.stem.split('_')[1]}.json"
            if ziel.exists():
                continue
            bild = Image.open(p); bild.load()
            (d / "img").mkdir(exist_ok=True)
            aus = []
            for z in det.detect(bild, emphasize_ink=True):
                name = f"img/{p.stem}_{z.id}.png"
                crop_line(bild, z.polygon).save(d / name)
                aus.append({"id": z.id, "bild": name, "box": [round(float(v), 1) for v in polygon_bounds(z.polygon)],
                            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in z.polygon]})
            ziel.write_text(json.dumps({"spalte": p.name, "bildgroesse": list(bild.size), "zeilen": aus},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{s} {p.name}: {len(aus)} Zeilen", flush=True)


def lesen(seiten: list[str]) -> None:
    p = import_module("02_paddle_lesen")
    modell = p.modell_laden(str(FT1))
    for s in seiten:
        d = AUS / s
        for zj in sorted(d.glob("zeilen_*.json")):
            daten = json.loads(zj.read_text(encoding="utf-8"))
            if all("text" in z for z in daten["zeilen"]):
                continue
            t = time.time()
            for z in daten["zeilen"]:
                z["text"], z["score"] = p.lesen(modell, d / z["bild"])
            daten["modell"] = "paddle-ft1"
            zj.write_text(json.dumps(daten, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{s} {zj.name}: {len(daten['zeilen'])} Zeilen in {time.time() - t:.0f} s", flush=True)


def norm(t: str) -> str:
    return " ".join(t.replace("-", "").split()).lower()


def zusammen(seiten: list[str]) -> None:
    from PIL import Image, ImageDraw
    from rapidfuzz import fuzz
    g = import_module("09_granite_nulltest")
    for s in seiten:
        d = AUS / s
        spalten = json.loads((d / "spalten.json").read_text())
        quelle = json.loads((d / "quelle.json").read_text())
        seite_bild = Image.open(SEITEN / f"{s}.jpg").convert("RGB")
        zeichnen = ImageDraw.Draw(seite_bild)
        bloecke, md = [], [f"# {s} (Weg K: Granite-Layout, Paddle-ft1-Text)", "",
                           f"Quelle: ZOP, IIIF `{quelle['iiif']}`", ""]
        for n, (x0, y0, x1, y1) in enumerate(spalten, 1):
            zl = json.loads((d / f"zeilen_{n}.json").read_text(encoding="utf-8"))
            W, H = zl["bildgroesse"]
            el = g.inhalt(g.elemente((d / f"spalte_{n}.xml").read_text(encoding="utf-8")))
            for e in el:
                e["px"] = [e["box"][0] * W / 512, e["box"][1] * H / 512, e["box"][2] * W / 512, e["box"][3] * H / 512] \
                    if len(e["box"]) == 4 else None
                e["zeilen"] = []
            rand = sorted(z["box"][0] for z in zl["zeilen"])[len(zl["zeilen"]) // 10]   # linker Satzrand (10. Perzentil)
            granite_spalte = norm(" ".join(e["text"] for e in el))
            frei = []
            for z in zl["zeilen"]:
                bx = z["box"]; cy = (bx[1] + bx[3]) / 2; cx = (bx[0] + bx[2]) / 2
                kand = [e for e in el if e["px"] and e["px"][1] - 3 <= cy <= e["px"][3] + 3
                        and e["px"][0] - 20 <= cx <= e["px"][2] + 20]
                if kand:
                    min(kand, key=lambda e: abs((e["px"][1] + e["px"][3]) / 2 - cy))["zeilen"].append(z)
                else:
                    frei.append(z)
            md.append(f"## Spalte {n}"); md.append("")
            folge = [("granite", e) for e in el] + [("frei", {"typ": "ohne_box", "zeilen": [z], "text": "", "px": None,
                                                             "y": z["box"][1]}) for z in frei]
            folge.sort(key=lambda t: (t[1]["px"][1] if t[1]["px"] else t[1]["y"]))
            # Granite-Boxen an der Einrückung reparieren: an jedem Eintragsanfang teilen (hinweis «geteilt»),
            # eingerückte Bruchstücke an den vorherigen Eintrag hängen (hinweis «angehaengt»)
            eintraege: list[dict] = []
            for art, e in folge:
                if not e["zeilen"]:
                    if art == "granite":   # Granite-Box ohne Kraken-Zeile: Granite-Text behalten, markieren
                        eintraege.append({"typ": e["typ"], "zeilen": [], "granite_text": e["text"],
                                          "flags": ["ohne_zeile"], "hinweise": []})
                    continue
                gruppen: list[list[dict]] = []
                for z in e["zeilen"]:
                    if z["box"][0] - rand < EINZUG or not gruppen:
                        gruppen.append([z])
                    else:
                        gruppen[-1].append(z)
                for k, gr in enumerate(gruppen):
                    anfang = gr[0]["box"][0] - rand < EINZUG
                    if not anfang and eintraege and eintraege[-1]["zeilen"]:
                        eintraege[-1]["zeilen"] += gr
                        eintraege[-1]["hinweise"].append("angehaengt")
                        continue
                    eintraege.append({"typ": e["typ"], "zeilen": list(gr), "granite_text": e["text"],
                                      "flags": ["ohne_box"] if art == "frei" else [],
                                      "hinweise": ["geteilt"] if len(gruppen) > 1 else []})
            paddle_spalte = norm(" ".join(z["text"] for z in zl["zeilen"]))
            for e in eintraege:
                if not e["zeilen"]:
                    if fuzz.partial_ratio(norm(e["granite_text"]), paddle_spalte) >= 100 * AEHNLICH:
                        continue   # Granite wiederholt einen Eintrag, den Paddle schon gelesen hat (Dublette)
                    bloecke.append({"spalte": n, "typ": e["typ"], "text": e["granite_text"], "quelle": "granite",
                                    "flags": e["flags"], "hinweise": []})
                    md.append(f"- ⚠️ *(nur Granite)* {e['granite_text']}")
                    continue
                txt = " ".join(z["text"] for z in e["zeilen"])
                flags = e["flags"]
                if fuzz.partial_ratio(norm(txt), granite_spalte) < 100 * AEHNLICH:
                    flags.append("granite_fehlt")
                if min(z["score"] for z in e["zeilen"]) < SCORE:
                    flags.append("paddle_unsicher")
                bloecke.append({"spalte": n, "typ": e["typ"], "text": txt, "zeilen":
                                [{"id": z["id"], "text": z["text"], "score": z["score"]} for z in e["zeilen"]],
                                "granite_text": e["granite_text"], "quelle": "paddle-ft1", "flags": flags,
                                "hinweise": sorted(set(e["hinweise"]))})
                md.append(f"- {'⚠️ ' if flags else ''}{txt}" + (f"  *({', '.join(flags)})*" if flags else ""))
                for z in e["zeilen"]:
                    poly = [(x + x0, y + y0) for x, y in z["polygon"]]
                    zeichnen.polygon(poly, outline=(220, 0, 0) if flags else (0, 150, 0), width=3)
            md.append("")
        n_fl = sum(bool(b["flags"]) for b in bloecke)
        n_blitz = sum(b["text"].count("⚡") for b in bloecke)
        n_rep = sum(bool(b["hinweise"]) for b in bloecke)
        kopf = (f"{len(bloecke)} Einträge, davon {n_fl} markiert, {n_rep} an der Einrückung repariert; "
                f"{sum(len(b.get('zeilen', [])) for b in bloecke)} Zeilen; ⚡ {n_blitz}×")
        md.insert(4, kopf); md.insert(5, "")
        (d / "ergebnis.json").write_text(json.dumps({"seite": s, "quelle": quelle, "spalten": spalten,
                                                     "bloecke": bloecke}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
        (d / "ergebnis.md").write_text("\n".join(md), encoding="utf-8")
        seite_bild.thumbnail((2000, 2000)); seite_bild.save(d / "overlay.jpg", quality=85)
        print(f"{s}: {kopf}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("schritt", choices=["holen", "layout", "zeilen", "lesen", "zusammen"])
    ap.add_argument("--seiten", nargs="+", required=True)
    a = ap.parse_args()
    if a.schritt == "holen":
        sys.path.insert(0, str(PROJEKT.parents[1] / "03_Resources" / "tools"))
    {"holen": holen, "layout": layout, "zeilen": zeilen, "lesen": lesen, "zusammen": zusammen}[a.schritt](a.seiten)


if __name__ == "__main__":
    main()
