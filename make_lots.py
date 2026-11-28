"""Liste les participants qui ont un bloc artefact et les répartit en lots (calcul final, protocole v2.1).

Un participant est retenu si l'un de ses *_metadata.json déclare un segment « artefact » dont le fichier existe.
Sortie : --out/lot_XX.txt (identifiants séparés par des espaces) et --out/participants.txt (liste complète).

Usage : python make_lots.py --data ./data --size 25 --out ./final_lots
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--size", type=int, default=25)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    keep = []
    for pdir in sorted(d for d in (a.data / "CURATED").iterdir() if d.is_dir()):
        for mfile in sorted(pdir.glob("*_metadata.json")):
            seg = json.loads(mfile.read_text())["dataset_export"]["segments"].get("artefact")
            if seg and (pdir / seg["file"]).exists():
                keep.append(pdir.name)
                break
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "participants.txt").write_text("\n".join(keep) + "\n")
    lots = [keep[i:i + a.size] for i in range(0, len(keep), a.size)]
    for k, lot in enumerate(lots):
        (a.out / f"lot_{k:02d}.txt").write_text(" ".join(lot) + "\n")
    print(f"{len(keep)} participants avec bloc artefact -> {len(lots)} lots de {a.size} au plus dans {a.out}")


if __name__ == "__main__":
    main()
