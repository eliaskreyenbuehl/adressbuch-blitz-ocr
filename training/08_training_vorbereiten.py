"""Schritt 9: Training vorbereiten: Konfiguration, erweiterte Startgewichte, Trainings- und Validierungsliste.

Plan: ../00_grundlagen/Plan_Blitz-Finetuning_2026-11-27.md (Training). Umgebung `.venv-train` (paddlepaddle 3.3.1,
Versionen in 50_training/requirements-train.lock.txt), Trainingscode PaddleOCR v3.4.1 in 50_training/PaddleOCR/
(unverändert, Tag v3.4.1 = 4e7a1c6, passt zu paddleocr 3.4.1 in `.venv`).

1. **Validierung:** 5 % der Trainingsseiten (Seed 20261202, nach Seiten wie in 06) werden zur Validierung beiseite
   gelegt. PaddleOCR wählt damit `best_accuracy`. Die Testseiten aus 06 bleiben unberührt; sie misst erst 07.
2. **Startgewichte:** `latin_PP-OCRv5_mobile_rec_pretrained.pdparams` (Baidu, sha256 065aaafb…). Unsere dict.txt =
   die 836 Zeichen des Basismodells in gleicher Reihenfolge + neue Zeichen hinten (– ⑪ ☜ ☞ ⚡). Die zwei Ausgabeschichten
   wachsen; ohne Anpassung würde PaddleOCR sie beim Laden verwerfen (nur Warnung) und von Null lernen.
   - CTC-Kopf (Lesung im Betrieb): Spalten [blank, 836 Zeichen, Leerzeichen] → [blank, 836, neue, Leerzeichen].
   - NRTR-Kopf (nur Hilfskopf im Training): Zeilen [blank,<unk>,<s>,</s>, 836, Leerzeichen, Rest] entsprechend.
   Neue Zeichen starten mit dem Mittel der vorhandenen Gewichte und der kleinsten Verzerrung (bias), also «selten».
3. **Konfiguration** aus `latin_PP-OCRv5_mobile_rec.yml`, Änderungen (Gründe):
   - `max_text_length` 25 → 80: 84 % unserer Zeilen sind länger als 25 Zeichen (Median 44, max 62); längere Zeilen
     verwirft PaddleOCR sonst stillschweigend.
   - Bildform 48×320 → 48×960 und `SimpleDataSet` statt `MultiScaleDataSet`, ohne `RecConAug`: Zeilen sind im Median
     13-mal so breit wie hoch (max 21). Bei 320 px blieben dem CTC-Kopf 40 Zeitschritte für 44 Zeichen.
   - Lernrate 5e-4 → 1e-4, Aufwärmen 1 Epoche, Epochen nach `--epochen`: Feinabstimmung, nicht Neutraining.

Ausgabe:  50_training/daten/{train_list,val_list}.txt, 50_training/gewichte/start_ft.pdparams,
          50_training/<name>.yml
Aufruf:   .venv-train/bin/python 10_scripts/08_training_vorbereiten.py --name probe --probe
          .venv-train/bin/python 10_scripts/08_training_vorbereiten.py --name ft1 --gpu --epochen 20
Training: cd 50_training/PaddleOCR && ../../.venv-train/bin/python tools/train.py -c ../<name>.yml
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

PROJEKT = Path(__file__).resolve().parents[1]
DATEN = PROJEKT / "20_data"
TRAIN = PROJEKT / "50_training"
PADDLEOCR = TRAIN / "PaddleOCR"
BASIS_YML = PADDLEOCR / "configs/rec/PP-OCRv5/multi_language/latin_PP-OCRv5_mobile_rec.yml"
BASIS_DICT = PADDLEOCR / "ppocr/utils/dict/ppocrv5_latin_dict.txt"
START = TRAIN / "gewichte" / "latin_PP-OCRv5_mobile_rec_pretrained.pdparams"
MAX_LEN = 80
BREITE = 960


def seite(pfad: str) -> str:
    stem = Path(pfad).stem              # 1882_0130_1_l0002
    return "_".join(stem.split("_")[:2])


def listen(anteil: float = 0.05, seed: int = 20261202) -> tuple[list[str], list[str]]:
    zeilen = (DATEN / "04_training" / "train.txt").read_text(encoding="utf-8").splitlines()
    test = {seite(z.split("\t")[0]) for z in (DATEN / "04_training" / "test.txt").read_text(encoding="utf-8").splitlines()}
    nach = defaultdict(list)
    for z in zeilen:
        nach[seite(z.split("\t")[0])].append(z)
    assert not test & set(nach), "Testseite in train.txt"
    seiten = sorted(nach)
    val = set(random.Random(seed).sample(seiten, max(1, round(anteil * len(seiten)))))
    return ([z for s in seiten if s not in val for z in nach[s]], [z for s in sorted(val) for z in nach[s]])


def gewichte_erweitern(ziel: Path) -> None:
    import paddle
    basis = BASIS_DICT.read_text(encoding="utf-8").splitlines()
    unser = (DATEN / "04_training" / "dict.txt").read_text(encoding="utf-8").splitlines()
    assert unser[: len(basis)] == basis, "dict.txt beginnt nicht mit der Zeichenliste des Basismodells"
    n_alt, neu = len(basis), len(unser) - len(basis)
    sd = paddle.load(str(START))

    def einfuegen(a: np.ndarray, pos: int, achse: int) -> np.ndarray:
        """`neu` Einträge vor Index `pos` einfügen (Mittelwert, bei Bias das Minimum)."""
        fuell = a.min() if a.ndim == 1 else a.mean(axis=achse, keepdims=True)
        block = np.repeat(np.asarray(fuell, dtype=a.dtype).reshape([1] * a.ndim if a.ndim == 1 else fuell.shape),
                          neu, axis=achse)
        return np.concatenate([a.take(range(pos), axis=achse), block, a.take(range(pos, a.shape[achse]), axis=achse)],
                              axis=achse)

    plan = {  # Schlüssel: (Achse, Position = Index des Leerzeichens im alten Kopf)
        "head.ctc_head.fc.weight": (1, 1 + n_alt), "head.ctc_head.fc.bias": (0, 1 + n_alt),
        "head.gtc_head.embedding.embedding.weight": (0, 4 + n_alt), "head.gtc_head.tgt_word_prj.weight": (1, 4 + n_alt),
    }
    for k, (achse, pos) in plan.items():
        alt = sd[k].numpy()
        sd[k] = paddle.to_tensor(einfuegen(alt, pos, achse))
        print(f"   {k}: {list(alt.shape)} → {list(sd[k].shape)}")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(sd, str(ziel))


def konfiguration(name: str, gpu: bool, epochen: int, probe: bool, batch: int, eval_schritte: int = 500) -> dict:
    c = yaml.safe_load(BASIS_YML.read_text(encoding="utf-8"))
    g = c["Global"]
    g.update(use_gpu=gpu, distributed=gpu, epoch_num=epochen, save_model_dir=f"../output/{name}",
             save_epoch_step=max(1, epochen // 4), pretrained_model="../gewichte/start_ft.pdparams",
             character_dict_path="../../20_data/04_training/dict.txt", save_res_path=f"../output/{name}/predicts.txt",
             d2s_train_image_shape=[3, 48, BREITE], print_batch_step=1 if probe else 20,
             eval_batch_step=[0, 5] if probe else [0, eval_schritte])
    c["Optimizer"]["lr"].update(learning_rate=1e-4, warmup_epoch=0 if probe else 1)
    c["Architecture"]["Head"]["head_list"][1]["NRTRHead"]["max_text_length"] = MAX_LEN
    form = {"RecResizeImg": {"image_shape": [3, 48, BREITE]}}
    keep = c["Train"]["dataset"]["transforms"][-1]
    c["Train"] = {
        "dataset": {"name": "SimpleDataSet", "data_dir": "../../20_data/",
                    "label_file_list": ["../daten/train_list.txt"],
                    "transforms": [{"DecodeImage": {"img_mode": "BGR", "channel_first": False}}, {"RecAug": None},
                                   {"MultiLabelEncode": {"max_text_length": MAX_LEN, "gtc_encode": "NRTRLabelEncode"}},
                                   form, keep]},
        "loader": {"shuffle": True, "batch_size_per_card": batch, "drop_last": True, "num_workers": 0 if probe else 8}}
    ev = c["Eval"]
    ev["dataset"]["data_dir"] = "../../20_data/"
    ev["dataset"]["label_file_list"] = ["../daten/val_list.txt"]
    ev["dataset"]["transforms"][2]["RecResizeImg"]["image_shape"] = [3, 48, BREITE]
    # Validierung Zeile für Zeile wie im Original: eval_mode lässt sehr breite Zeilen (Verhältnis > 20) über
    # BREITE hinaus wachsen (bis 1032 px), solche Bilder lassen sich nicht stapeln (HF-Lauf 03.12.2026).
    ev["loader"].update(batch_size_per_card=1, num_workers=0 if probe else 4)
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--epochen", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--zeilen", type=int, help="nur so viele Trainingszeilen (Zufall, Seed 1), für kurze Läufe")
    ap.add_argument("--eval-schritte", type=int, default=500, help="Validierung alle n Schritte")
    ap.add_argument("--probe", action="store_true", help="80 Train-, 16 Val-Zeilen, Batch 8, 1 Epoche (10 Schritte)")
    args = ap.parse_args()

    train, val = listen()
    if args.zeilen:
        train = random.Random(1).sample(train, args.zeilen)
    if args.probe:
        train, val = random.Random(1).sample(train, 80), val[:16]
        args.batch, args.epochen = 8, 1
    (TRAIN / "daten").mkdir(parents=True, exist_ok=True)
    tl, vl = TRAIN / "daten" / "train_list.txt", TRAIN / "daten" / "val_list.txt"
    if args.probe:
        tl, vl = tl.with_name("probe_train_list.txt"), vl.with_name("probe_val_list.txt")
    elif args.zeilen:
        tl = tl.with_name(f"train_list_{args.zeilen}.txt")
    tl.write_text("\n".join(train) + "\n", encoding="utf-8")
    vl.write_text("\n".join(val) + "\n", encoding="utf-8")
    print(f"Training {len(train)} Zeilen, Validierung {len(val)} Zeilen ({len({seite(z) for z in val})} Seiten)")

    start = TRAIN / "gewichte" / "start_ft.pdparams"
    if not start.exists():
        print("Startgewichte erweitern:")
        gewichte_erweitern(start)

    c = konfiguration(args.name, args.gpu, args.epochen, args.probe, args.batch, args.eval_schritte)
    c["Train"]["dataset"]["label_file_list"] = [f"../daten/{tl.name}"]
    c["Eval"]["dataset"]["label_file_list"] = [f"../daten/{vl.name}"]
    ziel = TRAIN / f"{args.name}.yml"
    ziel.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"→ {ziel.relative_to(PROJEKT)}\nStart: cd 50_training/PaddleOCR && ../../.venv-train/bin/python tools/train.py -c ../{ziel.name}")


if __name__ == "__main__":
    sys.exit(main())
