#!/bin/bash
# Trainingslauf auf HF Jobs (Projekt Blitz). Läuft im Container paddlepaddle/paddle:3.3.1-gpu-cuda12.6-cudnn9.5.
# Holt das private Dataset (Trainingsbilder, Listen, dict, Startgewichte, Konfiguration), klont PaddleOCR v3.4.1,
# wendet den Patch an, trainiert, exportiert und lädt die Ergebnisse nach ergebnisse/<name>/ im Dataset zurück.
# Aufruf (lokal): hf jobs run --flavor a10g-large --timeout 45m --secrets HF_TOKEN -e NAME=ft-kurz \
#                 paddlepaddle/paddle:3.3.1-gpu-cuda12.6-cudnn9.5 bash -c "$(cat 50_training/hf_job.sh)"
set -euo pipefail
REPO=eliaskre/blitz-training
: "${NAME:?NAME fehlt}"
echo "== Start $(date -u +%FT%TZ), Lauf $NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pip install -q -U "huggingface_hub>=1.0"
hf download "$REPO" --repo-type dataset --local-dir /work --exclude "ergebnisse/*" --exclude "20_data/02_zeilen/*"
tar -xf /work/bilder.tar -C /work   # Zeilenbilder als ein Archiv: 18'600 Einzeldateien brauchten 7 min
cd /work/50_training
git clone -q --depth 1 --branch v3.4.1 https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR
git apply ../patches/01_lcnetv3_trainpool.patch
python -m pip install -q -r requirements.txt
# Container ohne Grafikbibliotheken (libxcb): OpenCV nur headless, sonst scheitert der Import (Versuch 1, 03.12.)
python -m pip uninstall -q -y opencv-python opencv-contrib-python
python -m pip install -q --force-reinstall --no-deps opencv-contrib-python-headless "$(python -m pip show opencv-python-headless | sed -n 's/^Version: /opencv-python-headless==/p')"
python -c "import cv2, albumentations, paddle; print('cv2', cv2.__version__, 'paddle', paddle.__version__, 'GPU', paddle.device.cuda.device_count())"
mkdir -p "../output/$NAME"
echo "== Training $(date -u +%T)"
python tools/train.py -c "../$NAME.yml" 2>&1 | grep -v -i "warn" | tee "../output/$NAME/train_job.log"
echo "== Export $(date -u +%T)"
python tools/export_model.py -c "../$NAME.yml" -o Global.pretrained_model="../output/$NAME/best_accuracy" \
  Global.save_inference_dir="../output/$NAME/inference"
rm -f ../output/$NAME/*.pdopt ../output/$NAME/iter_epoch_*   # Optimiererzustand nicht hochladen (gross, unnötig)
hf upload "$REPO" "../output/$NAME" "ergebnisse/$NAME" --repo-type dataset
echo "== Ende $(date -u +%FT%TZ)"
