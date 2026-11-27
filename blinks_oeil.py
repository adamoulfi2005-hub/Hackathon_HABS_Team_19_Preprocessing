"""Clignements vus par l'eye-tracker recalé (contrôle indépendant de l'EEG, protocole v2.1).

Seulement pour les participants dont le regard a pu être recalé (garde == True dans out/recalage_lineaire.csv :
au moins 8 fenêtres de 20 s avec corrélation >= 0,5 entre gaze_x et F10-F9, écart médian à la droite <= 0,2 s).

Règle (la même que pour la validation du 27/11) :
  sur opticalaxisy_lef, pupildiameter_le et eyeballcenterz_l, écart à la médiane glissante (59 échantillons,
  environ 0,3 s) ramené en écarts robustes ; un instant est marqué si au moins 2 des 3 canaux dépassent 5 ;
  les marques à moins de 0,15 s d'intervalle forment un seul clignement.
  Recalage : temps EEG = (temps regard - a) / (1 + b).

Sortie : --out/blinks_oeil.csv (même format que blinks_fp.csv, seuil_uV = "oeil")
         --out/blinks_oeil_sessions.csv
Usage  : python blinks_oeil.py --data ./data --recalage out/recalage_lineaire.csv --out ./db
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CANAUX = ["opticalaxisy_lef", "pupildiameter_le", "eyeballcenterz_l"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--recalage", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()

    sys.path.insert(0, str(a.repo / "starting_notebooks"))
    from bdf_loader import load_bdf  # noqa: E402

    rc = pd.read_csv(a.recalage)
    rc = rc[rc["garde"].astype(str) == "True"].set_index("P")
    print(f"Participants recalés : {list(rc.index)}")
    rows, sessions = [], []
    for P in rc.index:
        pdir = a.data / "CURATED" / P
        for mfile in sorted(pdir.glob("*_metadata.json")):
            m = json.loads(mfile.read_text())
            day = m["dataset_export"]["day"]
            seg = m["dataset_export"]["segments"].get("artefact")
            if not seg or not (pdir / seg["file"]).exists():
                continue
            print(f"-> {seg['file']}")
            raw, df, chans = load_bdf(pdir / seg["file"])
            t0 = float(df["time_s"].iloc[0])
            g = df[["time_s"] + CANAUX].dropna().reset_index(drop=True)
            del df
            z = {}
            for n in CANAUX:
                r = g[n] - g[n].rolling(59, center=True, min_periods=10).median()
                d = (r - r.median()).abs()
                z[n] = d / (1.4826 * d.median())
            tf = g["time_s"][(pd.DataFrame(z) > 5).sum(axis=1) >= 2].to_numpy()
            ev = tf[np.r_[True, np.diff(tf) > 0.15]] if len(tf) else tf
            ev = (ev - rc.loc[P, "a"]) / (1 + rc.loc[P, "b"]) - t0  # recalage, puis même origine que build_dataset
            session = f"{P}_{day}"
            rows += [{"participant_id": P, "day": day, "session": session, "seuil_uV": "oeil",
                      "t_s": round(float(x), 3)} for x in ev]
            sessions.append({"participant_id": P, "day": day, "session": session, "traitee": True,
                             "n_oeil": len(ev)})
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["participant_id", "day", "session", "seuil_uV", "t_s"]).to_csv(
        a.out / "blinks_oeil.csv", index=False)
    pd.DataFrame(sessions).to_csv(a.out / "blinks_oeil_sessions.csv", index=False)
    print(pd.DataFrame(sessions).to_string(index=False))


if __name__ == "__main__":
    main()
