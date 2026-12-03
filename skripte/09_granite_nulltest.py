"""Schritt 9: Nulltest Granite Docling V2 2B (unverändert, MLX 8 bit) auf Adressbuch-Spalten und ganzen Seiten.

Plan: ../00_grundlagen/Plan_Granite-Docling-Finetuning_2026-12-03.md, «Schritt 1: Nulltest». Kostenlos, lokal (M5).
Frage: Was liest das Modell an Stelle von ⚡ (GT ‡), 📞 (GT ✆) und ①–⑳, wie gut ist der Text, wie schnell ist es?

Teil «lesen»: Prompt exakt `<doclang>`, temperature 0, max_tokens 16384. Je Bild DocLang roh speichern, dazu
Sekunden, Tokens und Bildgrösse. Das Modell kachelt intern (512×512, höchstens 32 Kacheln, Raster nach
Seitenverhältnis) und verkleinert dabei; Raster und wirksame Pixel werden je Bild festgehalten. Vorhandene
Ausgaben werden übersprungen (ein Abbruch kostet nichts).

Teil «auswerten»: Text je Element aus DocLang (Positions-Tokens und Tags weg, Boxen behalten), Soll-Zeilen:
- 1882–1957: 20_data/04_training/zeilen.jsonl (gedruckte Zeilen, ⚡ statt ‡, Kreisziffern umkreist).
- 1958–1974: 20_data/03_umbruch/gemini/<stem>.json (eintraege[].zeilen), ‡→⚡, ✆→📞. Herkunft: automatisch
  (Gemini-Umbruch der GT des Adressbuchprojekts), nicht von Hand geprüft.
Granite gibt Einträge statt gedruckter Zeilen aus. Darum keine Zeilen-DP wie zuordnen() in 04_vergleich.py,
sondern projizieren(): Granite-Text der Spalte per Ausrichtung auf die Soll-Zeilen verteilen; neben Lücken in
zeilen.jsonl (Zeilen ohne GT) wird zugeschnitten. Kennzahlen mit kennzahlen() und norm() aus 07_messen.py
(dieselbe Normalisierung und Formeln). Zusätzlich Spaltenebene (alles verkettet) und eine Variante mit
Abbildungsregel (feste Ersatzzeichen → Symbol). Paddle-Basis für dieselben Zeilen aus 30_evaluation/messung_paddle.json.

Eingabe:  30_evaluation/granite_nulltest/spalten.csv           Auswahl (Testseiten), Spalte ganze_seite
          20_data/01b_zop_spalten/<jahr>/<stem>.jpg           Spalte in voller Auflösung (ZOP)
          20_data/01b_zop_seiten/<jahr>_<page>.jpg            ganze Seite (ZOP)
          60_granite/granite-docling-v2-2b-8bit               Modell (lokal, mlx_vlm convert -q --q-bits 8)
Ausgabe:  30_evaluation/granite_nulltest/doclang/<name>.xml   DocLang roh (name = stem oder <seite>_seite)
          30_evaluation/granite_nulltest/doclang/<name>.json  Sekunden, Tokens, Bildgrösse, Raster, Abbruch
          30_evaluation/granite_nulltest/kennzahlen.json      Kennzahlen Granite vs. Paddle, Verwechsler, Tempo
          30_evaluation/granite_nulltest/zeilen.json          je Soll-Zeile Soll / Granite / Paddle
Aufruf:   .venv-granite/bin/python 10_scripts/09_granite_nulltest.py lesen --limit 1
          caffeinate -i .venv-granite/bin/python 10_scripts/09_granite_nulltest.py lesen
          .venv-granite/bin/python 10_scripts/09_granite_nulltest.py auswerten
"""

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
DATEN = PROJEKT / "20_data"
AUS = PROJEKT / "30_evaluation" / "granite_nulltest"
DOCLANG = AUS / "doclang"
MODELL = PROJEKT / "60_granite" / "granite-docling-v2-2b-8bit"
PROMPT = "<doclang>"
MAX_TOKENS = 16384


def auswahl() -> list[dict]:
    with (AUS / "spalten.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def auftraege() -> list[tuple[str, Path]]:
    """(name, bild) für alle Spalten, danach die ganzen Seiten."""
    rows = auswahl()
    a = [(r["stem"], DATEN / "01b_zop_spalten" / r["jahr"] / f"{r['stem']}.jpg") for r in rows]
    a += [(f"{r['seite']}_seite", DATEN / "01b_zop_seiten" / f"{r['seite']}.jpg") for r in rows if r["ganze_seite"] == "1"]
    return a


# ---------------------------------------------------------------- lesen

def lesen(args) -> None:
    import mlx.core as mx
    from PIL import Image
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    DOCLANG.mkdir(parents=True, exist_ok=True)
    offen = [(n, b) for n, b in auftraege() if not (DOCLANG / f"{n}.xml").exists()]
    if args.nur:
        offen = [(n, b) for n, b in offen if n in args.nur]
    if args.limit:
        offen = offen[: args.limit]
    if not offen:
        print("Nichts zu tun, alle Ausgaben vorhanden.")
        return
    t0 = time.time()
    model, processor = load(str(MODELL))
    print(f"Modell geladen in {time.time() - t0:.1f} s", flush=True)
    prompt = apply_chat_template(processor, model.config, PROMPT, num_images=1)
    ip = processor.image_processor
    for i, (name, bild) in enumerate(offen, 1):
        if not bild.exists():
            print(f"[{i}/{len(offen)}] {name}: Bild fehlt ({bild.relative_to(PROJEKT)})", flush=True)
            continue
        with Image.open(bild) as im:
            w, h = im.size
        rows, cols = ip.get_tile_grid(h, w)
        mx.reset_peak_memory()
        t = time.time()
        erg = generate(model, processor, prompt, image=[str(bild)], max_tokens=MAX_TOKENS, temperature=0.0,
                       verbose=False)
        sek = time.time() - t
        (DOCLANG / f"{name}.xml").write_text(erg.text, encoding="utf-8")
        meta = {"name": name, "bild": str(bild.relative_to(PROJEKT)), "bild_px": [w, h],
                "raster": [rows, cols], "wirksam_px": [cols * 512, rows * 512],
                "massstab": round(min(cols * 512 / w, rows * 512 / h), 3), "kacheln": rows * cols + int(rows * cols > 1),
                "sekunden": round(sek, 2), "prompt_tokens": erg.prompt_tokens, "ausgabe_tokens": erg.generation_tokens,
                "prompt_tps": round(erg.prompt_tps, 1), "ausgabe_tps": round(erg.generation_tps, 1),
                "peak_gb": round(erg.peak_memory, 2), "finish_reason": erg.finish_reason,
                "abgebrochen": erg.generation_tokens >= MAX_TOKENS,
                "prompt": PROMPT, "temperature": 0.0, "max_tokens": MAX_TOKENS, "modell": MODELL.name,
                "zeit": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (DOCLANG / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{i}/{len(offen)}] {name}: {w}x{h} px → Raster {rows}x{cols}, {sek:.1f} s, "
              f"{erg.generation_tokens} Tokens ({erg.generation_tps:.1f}/s), Peak {erg.peak_memory:.1f} GB"
              f"{'  ← max_tokens erreicht' if meta['abgebrochen'] else ''}", flush=True)


# ---------------------------------------------------------------- DocLang zerlegen

RAND = {"page_header", "page_footer"}   # Kopf- und Fusszeilen (layer furniture) zählen nicht zum Text


def _xml_parsen(xml: str):
    """DocLang als XML lesen; abgebrochene Ausgaben (max_tokens) bis zum letzten vollständigen Element kürzen."""
    import xml.etree.ElementTree as ET
    try:
        return ET.fromstring(xml), False
    except ET.ParseError:
        ende = xml.rfind("</")
        while ende > 0:
            schluss = xml.find(">", ende)
            try:
                return ET.fromstring(xml[: schluss + 1] + "</doclang>"), True
            except ET.ParseError:
                ende = xml.rfind("</", 0, ende)
        return ET.fromstring("<doclang/>"), True


def elemente(xml: str) -> list[dict]:
    """Blatt-Elemente in Lesereihenfolge: Typ, Box (4 location-Werte, 0–511), Ebene (layer) und Text.

    Positions-Tokens (<location value=…/>) und Tags fallen weg, CDATA wird Text. Elemente, die selbst nur
    Unterelemente mit Text enthalten (Listen, Tabellen), werden aufgelöst."""
    wurzel, gekuerzt = _xml_parsen(xml)
    aus = []

    def blatt(el, ebene: str) -> None:
        kinder = [k for k in el if k.tag not in ("location", "layer")]
        layer = next((k.get("value") for k in el if k.tag == "layer"), ebene)
        if any(k.tag == "ldiv" for k in el):
            # Liste: <ldiv><marker>•</marker></ldiv><location…/>×4 Text <ldiv>… Text steht in den tails.
            # Der Marker (meist «•») ersetzt in Granite oft den Wiederholungsstrich «—»; er wird nicht als Text
            # gezählt, aber je Eintrag festgehalten.
            punkt = None
            for k in el:
                if k.tag == "ldiv":
                    punkt = {"typ": "list_item", "box": [], "ebene": layer or "", "marker": "".join(k.itertext()),
                             "teile": [k.tail or ""], "gekuerzt": gekuerzt}
                    aus.append(punkt)
                elif punkt is None:
                    continue
                elif k.tag == "location":
                    punkt["box"].append(int(k.get("value")))
                    punkt["teile"].append(k.tail or "")
                else:
                    punkt["teile"] += ["".join(k.itertext()), k.tail or ""]
            for p in aus:
                if "teile" in p:
                    zeilen = [z.strip() for z in "".join(p.pop("teile")).split("\n") if z.strip()]
                    p["box"] = p["box"][:4]
                    p.update(text=" ".join(zeilen), zeilen=zeilen)
            return
        # Tabellen (<table><rhed/>Text<ecel/><nl/>…): Text steht in den tails leerer Zellmarken → Blatt, <nl/> = Zeile
        text_in_tails = any((k.tail or "").strip() for k in kinder)
        if kinder and not (el.text or "").strip() and not text_in_tails and all(k.tag not in ("br",) for k in kinder):
            for k in kinder:
                blatt(k, layer)
            return
        box = [int(k.get("value")) for k in el if k.tag == "location"][:4]
        teile = [el.text or ""]
        for k in el:
            if k.tag in ("br", "nl"):
                teile.append("\n")
            elif k.tag not in ("location", "layer"):
                teile.append("".join(k.itertext()))
            teile.append(k.tail or "")
        text = "".join(teile)
        zeilen = [z.strip() for z in text.split("\n") if z.strip()]
        aus.append({"typ": el.tag, "box": box, "ebene": layer or "", "text": " ".join(zeilen), "zeilen": zeilen,
                    "gekuerzt": gekuerzt})

    for el in wurzel:
        blatt(el, "")
    return aus


def inhalt(el: list[dict]) -> list[dict]:
    return [e for e in el if e["typ"] not in RAND and e["ebene"] != "furniture" and e["text"]]


def projizieren(soll: list[str], ist: str) -> list[str]:
    """Granite-Text (Spalte, verkettet) auf die Soll-Zeilen verteilen.

    Granite gibt meist Einträge statt gedruckter Zeilen aus und trennt oder verbindet sie anders. Darum keine
    Zeilen-Zuordnung per DP, sondern: Soll-Zeilen mit Leerzeichen verketten, Ausrichtung ohne Ersetzungen
    (Indel = längste gemeinsame Teilfolge; Striche vereinheitlicht) zum Granite-Text, Zeilengrenzen über die
    gleich gelesenen Zeichen in den Granite-Text übertragen. Liegt an einer Grenze ungleich gelesener Text
    (z. B. «§» statt «⚡» am Zeilenanfang, «Ø» statt «📞» am Zeilenende), geht er an die Zeile, deren Soll-Zeichen
    an dieser Stelle fehlen; fehlen auf beiden Seiten welche, wird am ersten Leerzeichen geteilt.
    Summe der Zeilendistanzen ≈ Distanz der ganzen Spalte."""
    from rapidfuzz.distance import Indel
    S = " ".join(soll)
    strich = str.maketrans({"—": "-", "–": "-"})
    treffer: list[int | None] = [None] * len(S)
    for op in Indel.opcodes(S.translate(strich), ist.translate(strich)):
        if op.tag == "equal":
            for i in range(op.src_start, op.src_end):
                treffer[i] = op.dest_start + (i - op.src_start)
    starts, pos = [], 0
    for z in soll:
        starts.append(pos)
        pos += len(z) + 1
    grenzen = [0]
    for k in range(1, len(soll)):
        st = starts[k]
        trenn = st - 1
        if treffer[trenn] is not None:
            grenzen.append(treffer[trenn])
            continue
        L = next((i for i in range(trenn - 1, -1, -1) if treffer[i] is not None), None)
        R = next((i for i in range(st, len(S)) if treffer[i] is not None), None)
        gL = treffer[L] + 1 if L is not None else 0
        gR = treffer[R] if R is not None else len(ist)
        gL = max(gL, grenzen[-1])
        gR = max(gR, gL)
        schwanz = S[(L + 1 if L is not None else 0):trenn].strip()
        kopf = S[st:(R if R is not None else len(S))].strip()
        if not kopf:
            g = gR
        elif not schwanz:
            g = gL
        else:
            luecke = ist[gL:gR]
            leer = luecke.strip().find(" ")
            g = gL + (len(luecke) - len(luecke.lstrip())) + leer if leer >= 0 else gR
        grenzen.append(g)
    grenzen.append(len(ist))
    return [ist[grenzen[k]:grenzen[k + 1]].strip() for k in range(len(soll))]


# ---------------------------------------------------------------- auswerten

def soll_zeilen(row: dict) -> list[dict]:
    """Soll-Zeilen einer Spalte mit Eintrags-Kennung und Herkunft."""
    if row["periode"] == "1882-1957":
        aus = []
        for l in (DATEN / "04_training" / "zeilen.jsonl").open(encoding="utf-8"):
            z = json.loads(l)
            if z["spalte"] == row["stem"]:
                aus.append({"id": f"{z['spalte']}_{z['zeile']}", "text": z["text"], "review": z["review"],
                            "eintrag": (z.get("eintraege") or [""])[0], "nr": int(z["zeile"][1:])})
        # Lücken: Kraken-Zeilen ohne Soll (z. B. Kopfzeile oder Zeile, die in 06 keine GT bekam). Granite liest
        # sie trotzdem; ihr Text darf nicht als Fehler der Nachbarzeile zählen (siehe zuschneiden()).
        linien = json.loads((DATEN / "02_zeilen" / row["jahr"] / f"{row['stem']}.lines.json").read_text(encoding="utf-8"))
        alle_nr = sorted(int(l["id"][1:]) for l in linien["zeilen"])
        vorhanden = {z["nr"] for z in aus}
        for i, z in enumerate(aus):
            z["luecke_vor"] = any(n not in vorhanden for n in alle_nr if n < z["nr"] and
                                  (i == 0 or n > aus[i - 1]["nr"]))
            z["luecke_nach"] = any(n not in vorhanden for n in alle_nr if n > z["nr"] and
                                   (i + 1 == len(aus) or n < aus[i + 1]["nr"]))
        return aus
    gem = json.loads((DATEN / "03_umbruch" / "gemini" / f"{row['stem']}.json").read_text(encoding="utf-8"))
    aus, n = [], 0
    for e in gem["eintraege"]:
        for z in e["zeilen"]:
            n += 1
            aus.append({"id": f"{row['stem']}_g{n:04d}", "text": z.replace("‡", "⚡").replace("✆", "📞"),
                        "review": "auto", "eintrag": e["id"]})
    return aus


def zuschneiden(soll: str, ist: str) -> str:
    """Granite-Stück einer Soll-Zeile neben einer Soll-Lücke auf den passenden Teil kürzen.

    Liest Granite eine Zeile, für die es kein Soll gibt, landet ihr Text bei der Nachbarzeile. Ist das Stück
    deutlich länger als das Soll (> 1,3×), gilt der best passende Ausschnitt (rapidfuzz partial_ratio_alignment),
    auf Wortgrenzen erweitert."""
    from rapidfuzz import fuzz
    if len(ist) <= 1.3 * len(soll) + 3:
        return ist
    al = fuzz.partial_ratio_alignment(soll, ist)
    a, b = al.dest_start, al.dest_end
    while a > 0 and ist[a - 1] != " ":
        a -= 1
    while b < len(ist) and ist[b] != " ":
        b += 1
    return ist[a:b].strip()


def verwechsler(soll: str, ist: str, zeichen: str, zaehler: Counter) -> None:
    """Je Symbol im Soll: was steht in der Lesung an dieser Stelle?

    Ausrichtung ohne Ersetzungen (Indel, längste gemeinsame Teilfolge) auf Fassungen mit vereinheitlichten
    Strichen (— – → -): Sonst «ersetzt» Levenshtein ein 📞 am Zeilenende gern durch den Strich des nächsten
    Eintrags (Scheinverwechsler). Fehlt das Symbol, zählt der an derselben Stelle eingeschobene Text (bis
    3 Zeichen) als Verwechsler, sonst «(nichts)»."""
    from rapidfuzz.distance import Indel
    pos = [i for i, c in enumerate(soll) if c in zeichen]
    if not pos:
        return
    strich = str.maketrans({"—": "-", "–": "-"})
    a_, b_ = soll.translate(strich), ist.translate(strich)
    ops = list(Indel.opcodes(a_, b_))
    for p in pos:
        for k, op in enumerate(ops):
            if op.src_start <= p < op.src_end:
                if op.tag == "equal":
                    zaehler["(richtig)"] += 1
                    break
                ein = ""
                if op.tag == "replace":
                    ein = b_[op.dest_start:op.dest_end]
                elif k + 1 < len(ops) and ops[k + 1].tag == "insert" and ops[k + 1].src_start == op.src_end:
                    ein = b_[ops[k + 1].dest_start:ops[k + 1].dest_end]
                elif k > 0 and ops[k - 1].tag == "insert" and ops[k - 1].src_end == op.src_start:
                    ein = b_[ops[k - 1].dest_start:ops[k - 1].dest_end]
                ein = ein.strip()
                zaehler[ein[:3] if ein else "(nichts)"] += 1
                break


def auswerten(args) -> None:
    from rapidfuzz.distance import Levenshtein
    messen = import_module("07_messen")
    vergleich = import_module("04_vergleich")
    norm = messen.norm

    paddle = {z["id"]: z["ist"] for z in json.loads((PROJEKT / "30_evaluation" / "messung_paddle.json")
                                                     .read_text(encoding="utf-8"))["zeilen"]}
    alle, spaltenweise = [], []
    vw = {name: Counter() for name in messen.SYMBOLE}
    vw_paddle = {name: Counter() for name in messen.SYMBOLE}
    tempo = []
    for row in auswahl():
        stem = row["stem"]
        xml_p = DOCLANG / f"{stem}.xml"
        if not xml_p.exists():
            print(f"{stem}: keine Ausgabe, übersprungen")
            continue
        meta = json.loads((DOCLANG / f"{stem}.json").read_text(encoding="utf-8"))
        el_alle = elemente(xml_p.read_text(encoding="utf-8"))
        el = inhalt(el_alle)
        soll = soll_zeilen(row)
        g_text = norm(" ".join(e["text"] for e in el))
        stuecke = projizieren([norm(s["text"]) for s in soll], g_text)
        zeilen = []
        for s, ist in zip(soll, stuecke):
            if s.get("luecke_vor") or s.get("luecke_nach"):
                ist = zuschneiden(norm(s["text"]), norm(ist))
            z = {"id": s["id"], "jahr": int(stem[:4]), "periode": row["periode"], "review": s["review"],
                 "eintrag": s["eintrag"], "soll": norm(s["text"]), "ist": norm(ist)}
            z["aehnlichkeit"] = round(Levenshtein.normalized_similarity(z["soll"], z["ist"]), 3)
            if s["id"] in paddle:
                z["paddle"] = norm(paddle[s["id"]])
            zeilen.append(z)
        alle += zeilen
        # Verwechsler auf Spaltenebene (Zeilengrenzen der Projektion verfälschen sonst die Stelle)
        s_spalte = " ".join(z["soll"] for z in zeilen)
        for name, zeichen in messen.SYMBOLE.items():
            verwechsler(s_spalte, g_text, zeichen, vw[name])
            if all("paddle" in z for z in zeilen):
                verwechsler(s_spalte, " ".join(z["paddle"] for z in zeilen), zeichen, vw_paddle[name])

        # Spaltenebene: Soll-Einträge ohne Trennstriche zusammengefügt (wie 04_vergleich.zusammenfuegen)
        eintraege: dict[str, list[str]] = {}
        for s in soll:
            eintraege.setdefault(s["eintrag"] or s["id"], []).append(s["text"])
        s_all = norm(" ".join(vergleich.zusammenfuegen(v) for v in eintraege.values()))
        cer_sp = Levenshtein.distance(s_all, g_text) / max(len(s_all), 1)
        cer_sp_os = (Levenshtein.distance(messen.ohne_symbole(s_all), messen.ohne_symbole(g_text))
                     / max(len(messen.ohne_symbole(s_all)), 1))
        # Variante: Listenmarker «•» als Wiederholungsstrich «—» lesen (Granite macht aus «— Vorname» Listen)
        g_marker = norm(" ".join(("— " if e.get("marker") else "") + e["text"] for e in el))
        cer_sp_marker = Levenshtein.distance(s_all, g_marker) / max(len(s_all), 1)

        # Aussetzer
        g_norm = [norm(e["text"]) for e in el if len(norm(e["text"])) >= 12]
        zc = Counter(g_norm)
        wiederholt = sum(n - 1 for n in zc.values() if n > 1)
        in_folge = sum(1 for a_, b_ in zip(g_norm, g_norm[1:]) if a_ == b_)
        ausgelassen = [z["id"] for z in zeilen if len(z["soll"]) >= 6 and z["aehnlichkeit"] < 0.3]
        spaltenweise.append({
            "stem": stem, "periode": row["periode"], "soll_zeilen": len(soll), "soll_eintraege": len(eintraege),
            "granite_elemente": len(el), "granite_rand": len(el_alle) - len(el),
            "typen": dict(Counter(e["typ"] for e in el_alle)),
            "granite_zeilen_in_elementen": sum(len(e["zeilen"]) for e in el),
            "wiederholte_elemente": wiederholt, "wiederholt_in_folge": in_folge,
            "ausgelassene_zeilen": len(ausgelassen), "ausgelassen_ids": ausgelassen,
            "abgebrochen": meta["abgebrochen"],
            "cer_spalte": round(cer_sp, 4), "cer_spalte_ohne_symbole": round(cer_sp_os, 4),
            "cer_spalte_marker_als_strich": round(cer_sp_marker, 4),
            "listenpunkte": sum(1 for e in el if e.get("marker")),
            "soll_zeichen": len(s_all), "granite_zeichen": len(g_text),
            "sekunden": meta["sekunden"], "ausgabe_tokens": meta["ausgabe_tokens"], "ausgabe_tps": meta["ausgabe_tps"],
            "bild_px": meta["bild_px"], "raster": meta["raster"], "massstab": meta["massstab"]})
        tempo.append(meta)

    def gruppe(f, feld="ist") -> dict:
        z = [{"soll": x["soll"], "ist": x[feld], "review": x["review"]} for x in alle if f(x) and feld in x]
        return messen.kennzahlen(z)

    alt = lambda x: x["periode"] == "1882-1957"
    neu = lambda x: x["periode"] == "1958-1974"
    geprueft = lambda x: alt(x) and x["review"] != "auto"
    mit_paddle = lambda x: alt(x) and "paddle" in x

    # Variante «Abbildungsregel»: feste Ersatzzeichen aus den Verwechslern oben auf die Symbole abbilden.
    # Achtung: aus denselben Testspalten abgeleitet (optimistisch), nur als Grössenordnung für Weg «Regel».
    regel = {"1882-1957": {"§": "⚡", "⋨": "⚡", "Δ": "⚡", "≥": "⚡", "Ế": "⚡"}, "1958-1974": {"Ø": "📞", "☐": "📞"}}
    abbildung = {}
    for per, tab in regel.items():
        z = [{"soll": x["soll"], "ist": norm(x["ist"].translate(str.maketrans(tab)))} for x in alle if x["periode"] == per]
        abbildung[per] = {"regel": tab, **messen.kennzahlen(z)}

    spalten_ebene = {}
    for per in ("1882-1957", "1958-1974"):
        sp = [s for s in spaltenweise if s["periode"] == per]
        sz = sum(s["soll_zeichen"] for s in sp)
        spalten_ebene[per] = {
            "spalten": len(sp),
            "cer": round(sum(s["cer_spalte"] * s["soll_zeichen"] for s in sp) / max(sz, 1), 4),
            "cer_ohne_symbole": round(sum(s["cer_spalte_ohne_symbole"] * s["soll_zeichen"] for s in sp) / max(sz, 1), 4),
            "cer_marker_als_strich": round(sum(s["cer_spalte_marker_als_strich"] * s["soll_zeichen"] for s in sp) / max(sz, 1), 4),
            "hinweis": "ganze Spalte verkettet, Soll-Einträge ohne Trennstriche zusammengefügt; Kopfzeilen weg"
                       + ("; ÜBERSCHÄTZT: zeilen.jsonl hat Lücken (Zeilen ohne GT), Granite liest diese mit"
                          if per == "1882-1957" else "")}

    seiten = []
    for n, _ in auftraege():
        if n.endswith("_seite") and (DOCLANG / f"{n}.json").exists():
            m = json.loads((DOCLANG / f"{n}.json").read_text(encoding="utf-8"))
            el = elemente((DOCLANG / f"{n}.xml").read_text(encoding="utf-8"))
            m["elemente"] = len(el)
            m["typen"] = dict(Counter(e["typ"] for e in el))
            m["boxen_x_mitte"] = sorted(Counter(round((e["box"][0] + e["box"][2]) / 2 / 32) * 32 for e in el if len(e["box"]) == 4).items())
            seiten.append(m)

    def tempo_sum(ms: list[dict]) -> dict:
        if not ms:
            return {}
        s = sum(m["sekunden"] for m in ms)
        t = sum(m["ausgabe_tokens"] for m in ms)
        return {"anzahl": len(ms), "s_mittel": round(s / len(ms), 1), "s_min": min(m["sekunden"] for m in ms),
                "s_max": max(m["sekunden"] for m in ms), "ausgabe_tokens_mittel": round(t / len(ms)),
                "ausgabe_tokens_je_s": round(t / s, 1),
                "prompt_tokens_mittel": round(sum(m["prompt_tokens"] for m in ms) / len(ms)),
                "peak_gb_max": max(m["peak_gb"] for m in ms)}

    erg = {
        "modell": MODELL.name, "prompt": PROMPT, "temperature": 0.0, "max_tokens": MAX_TOKENS,
        "normalisierung": "wie 07_messen.py: NFC, Leerraum zu einem Leerzeichen, Ränder weg; Symbole ⚡ 📞 ①–⑳",
        "zeilen_methode": "Granite-Text der Spalte (ohne Kopf-/Fusszeilen) per Levenshtein-Ausrichtung auf die "
                          "Soll-Zeilen verteilt (projizieren()), da Granite Einträge statt Zeilen ausgibt",
        "soll_herkunft": {"1882-1957": "20_data/04_training/zeilen.jsonl, menge=test (Testseiten Paddle)",
                          "1958-1974": "20_data/03_umbruch/gemini, ‡→⚡ ✆→📞, automatisch, nicht handgeprüft"},
        "granite": {"1882-1957": gruppe(alt), "1882-1957_nur_geprueft": gruppe(geprueft),
                    "1882-1957_zeilen_mit_paddle": gruppe(mit_paddle), "1958-1974": gruppe(neu)},
        "paddle_basis": {"1882-1957_zeilen_mit_paddle": gruppe(mit_paddle, "paddle"),
                         "1882-1957_nur_geprueft": gruppe(lambda x: geprueft(x) and "paddle" in x, "paddle"),
                         "hinweis": "latin_PP-OCRv5_mobile_rec aus 30_evaluation/messung_paddle.json, gleiche "
                                    "Soll-Zeilen; für 1958–1974 gibt es keine Paddle-Messung"},
        "spaltenebene": spalten_ebene,
        "granite_mit_abbildungsregel": abbildung,
        "verwechsler_granite": {k: v.most_common(10) for k, v in vw.items()},
        "verwechsler_paddle": {k: v.most_common(10) for k, v in vw_paddle.items()},
        "tempo": {"spalten": tempo_sum(tempo), "seiten": tempo_sum(seiten)},
        "spalten": spaltenweise, "seiten": seiten,
    }
    (AUS / "kennzahlen.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    (AUS / "zeilen.json").write_text(json.dumps(alle, ensure_ascii=False, indent=1), encoding="utf-8")
    for quelle in ("granite", "paddle_basis"):
        for k, v in erg[quelle].items():
            if isinstance(v, dict) and v.get("zeilen"):
                print(f"{quelle:<12} {k:<28} {v['zeilen']:>5} Zeilen  CER {100 * v['cer']:5.2f} %  ohne Symbole "
                      f"{100 * v['cer_ohne_symbole']:5.2f} %", {n: (v[n]['soll'], v[n]['f1']) for n in messen.SYMBOLE if n in v})
    print("Spaltenebene:", spalten_ebene)
    for per, v in abbildung.items():
        print(f"mit Abbildungsregel {per}: CER {100 * v['cer']:.2f} %",
              {n: (v[n]['precision'], v[n]['recall'], v[n]['f1']) for n in messen.SYMBOLE if n in v})
    for k, v in erg["verwechsler_granite"].items():
        print(f"Granite statt {k}:", ", ".join(f"«{a}» {n}" for a, n in v))
    print("Tempo:", erg["tempo"])
    print(f"→ {(AUS / 'kennzahlen.json').relative_to(PROJEKT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="teil", required=True)
    a = sub.add_parser("lesen")
    a.add_argument("--limit", type=int)
    a.add_argument("--nur", nargs="*", help="nur diese Namen (stem oder <seite>_seite)")
    sub.add_parser("auswerten")
    args = ap.parse_args()
    lesen(args) if args.teil == "lesen" else auswerten(args)


if __name__ == "__main__":
    sys.exit(main())
