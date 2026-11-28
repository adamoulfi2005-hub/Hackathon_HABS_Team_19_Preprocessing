#!/bin/bash
# Calcul final du protocole v2.1, en local, par lots (la mémoire limite la taille d'un lot).
# Reprise automatique : un lot terminé contient un fichier « done » et n'est pas recalculé.
# Usage : nohup bash run_final.sh > calcul_final.log 2>&1 &
set -euo pipefail

python make_lots.py --data ./data --size 25 --out ./final_lots

for f in final_lots/lot_*.txt; do
  d="${f%.txt}"
  if [ -f "$d/done" ]; then echo "== $d déjà fait"; continue; fi
  P=$(cat "$f")
  echo "== $d : $(date +%H:%M) : $P"
  python build_dataset.py --data ./data --out "$d/db" --source CURATED --step 0.5 --filter --bad-auto --participants $P
  python features.py --db "$d/db" --out "$d/results" --source CURATED_filtre_auto
  python blinks_fp.py --data ./data --source CURATED --out "$d/db" --participants $P
  rm -f "$d"/db/windows_*.npz   # fichier intermédiaire lourd, plus utile après features.py
  touch "$d/done"
done

echo "== fusion des lots : $(date +%H:%M)"
python merge_lots.py --lots final_lots/lot_*/ --out final

echo "== évaluation finale : $(date +%H:%M)"
python evaluate_v21.py --features final/results/features_CURATED_filtre_auto.csv \
  --ptp-channels final/results/ptp_channels_CURATED_filtre_auto.npz \
  --blinks final/db/blinks_fp.csv --blinks-oeil db/blinks_oeil.csv \
  --out results/v21_final | tee results/v21_final_sortie.txt
echo "== fin : $(date +%H:%M)"
