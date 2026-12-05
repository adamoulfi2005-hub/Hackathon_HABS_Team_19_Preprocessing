#!/usr/bin/env bash
# Télécharge la partie du dataset HABS utile pour le travail sur la qualité du signal EEG.
# À lancer depuis la racine du repo, une fois l'accès Hugging Face validé.
#   bash download_data.sh            -> tables + P001 à P010 (artefact et resting, les deux sources)
#   N=50 bash download_data.sh       -> pareil sur les 50 premiers participants
set -euo pipefail

REPO="HABSteam/multimodal-eeg-emotion"
N="${N:-10}"
OUT="./data"

hf auth whoami >/dev/null 2>&1 || hf auth login

# 1. Les tables (labels, marqueurs, participants)
hf download "$REPO" --repo-type dataset --local-dir "$OUT" --include "*.csv"

# 2. Blocs artefact et resting-state + metadata, CURATED et PREPROCESSED
#    (environ 65 Mo par participant et par source)
patterns=()
for i in $(seq 1 "$N"); do
  p=$(printf "P%03d" "$i")
  for src in CURATED PREPROCESSED; do
    patterns+=("$src/$p/*artefact*" "$src/$p/*resting-state*" "$src/$p/*metadata.json")
  done
done
hf download "$REPO" --repo-type dataset --local-dir "$OUT" --include "${patterns[@]}"

grep -qxF "data/" .gitignore 2>/dev/null || echo "data/" >> .gitignore
echo "OK. Ensuite : python build_dataset.py --data ./data --out ./db"
