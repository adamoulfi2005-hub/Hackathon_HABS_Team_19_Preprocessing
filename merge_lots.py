"""Fusionne les lots calculés sur le serveur (calcul final) en un seul jeu de fichiers pour evaluate_v21.py.

Chaque lot (dossier lot_XX/) contient :
  results/features_CURATED_filtre_auto.csv, results/ptp_channels_CURATED_filtre_auto.npz,
  db/blinks_fp.csv, db/blinks_fp_sessions.csv
Contrôles : même nombre de lignes entre chaque CSV et son npz, mêmes électrodes dans le même ordre partout,
aucun participant présent dans deux lots.

Usage : python merge_lots.py --lots ./serveur/lot_* --out ./final
Puis  : python evaluate_v21.py --features final/results/features_CURATED_filtre_auto.csv \
            --ptp-channels final/results/ptp_channels_CURATED_filtre_auto.npz \
            --blinks final/db/blinks_fp.csv --out results/v21_final
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TAG = "CURATED_filtre_auto"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lots", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    feats, Ps, blinks, sess, seen, ch_ref = [], [], [], [], {}, None
    for lot in sorted(a.lots):
        f = pd.read_csv(lot / "results" / f"features_{TAG}.csv")
        z = np.load(lot / "results" / f"ptp_channels_{TAG}.npz")
        P, ch = z["P"], [str(c) for c in z["ch_names"]]
        if len(f) != len(P):
            raise SystemExit(f"ARRÊT : {lot} : {len(f)} lignes dans le CSV mais {len(P)} dans le npz")
        if ch_ref is None:
            ch_ref = ch
        elif ch != ch_ref:
            raise SystemExit(f"ARRÊT : {lot} : électrodes différentes du premier lot")
        for p in f["participant_id"].unique():
            if p in seen:
                raise SystemExit(f"ARRÊT : {p} présent dans {seen[p]} et {lot}")
            seen[p] = lot.name
        feats.append(f)
        Ps.append(P)
        blinks.append(pd.read_csv(lot / "db" / "blinks_fp.csv"))
        sess.append(pd.read_csv(lot / "db" / "blinks_fp_sessions.csv"))
        print(f"{lot.name} : {f['participant_id'].nunique()} participants, {len(f)} fenêtres")

    (a.out / "results").mkdir(parents=True, exist_ok=True)
    (a.out / "db").mkdir(parents=True, exist_ok=True)
    pd.concat(feats, ignore_index=True).to_csv(a.out / "results" / f"features_{TAG}.csv", index=False)
    np.savez_compressed(a.out / "results" / f"ptp_channels_{TAG}.npz", P=np.concatenate(Ps), ch_names=np.array(ch_ref))
    pd.concat(blinks, ignore_index=True).to_csv(a.out / "db" / "blinks_fp.csv", index=False)
    pd.concat(sess, ignore_index=True).to_csv(a.out / "db" / "blinks_fp_sessions.csv", index=False)
    print(f"\nTotal : {len(seen)} participants, {sum(len(x) for x in feats)} fenêtres -> {a.out}")


if __name__ == "__main__":
    main()
