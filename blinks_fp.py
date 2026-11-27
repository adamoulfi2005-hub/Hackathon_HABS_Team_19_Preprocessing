"""Détecteur de clignements Fp1/Fp2 FIGÉ (protocole v2.1, partie 2 du document de référence).

Règle (fixée le 27/11 avant tout calcul) :
  Fp1+Fp2 moyennées, signal brut CURATED, passe-bande Butterworth ordre 2 de 0,5 à 15 Hz (phase nulle).
  Clignement = pic de proéminence >= seuil (50 µV ; 35 et 75 µV en analyse de sensibilité),
  largeur 0,05 à 0,5 s, au moins 0,2 s entre deux pics.
Validation (27/11, repos du bloc artefact, 8 participants dont le regard a pu être recalé, tolérance ±0,25 s) :
  92 % des clignements vus par l'eye-tracker sont trouvés par ce détecteur (407/442) ;
  75 % de ses détections sont confirmées par l'eye-tracker (407/545, borne basse : le détecteur oculaire en rate).
  Recalage du regard : temps EEG = (temps regard - a) / (1 + b), a et b par participant (out/recalage_lineaire.csv).

Sert UNIQUEMENT à nettoyer les négatifs de Q1 (2e repos du bloc artefact). Jamais pour évaluer Q2.

Valeurs manquantes : si Fp1 ou Fp2 en contient plus de 1 %, la session est marquée « non traitée »
(evaluate_v21.py l'exclut des variantes nettoyées) ; en dessous, les trous sont comblés par interpolation
linéaire avant le filtrage (un seul NaN rendrait sinon tout le signal filtré vide, donc 0 clignement).

Sorties dans --out
  blinks_fp.csv           une ligne par clignement : participant_id, day, session, seuil_uV, t_s
                          (t_s = secondes depuis le début du fichier, même origine que t_start_s de build_dataset)
  blinks_fp_sessions.csv  une ligne par session : traitee (True/False), % de valeurs manquantes, nb de clignements
                          par seuil, durée, instant du 1er marqueur 10000 (contrôle des origines de temps)

Usage
  python blinks_fp.py --data ./data --source CURATED --out ./db
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

SEUILS = (35, 50, 75)  # µV ; 50 = règle principale
MAX_NAN = 0.01


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--source", default="CURATED", choices=["CURATED", "PREPROCESSED"])
    p.add_argument("--participants", nargs="*")
    a = p.parse_args()

    sys.path.insert(0, str(a.repo / "starting_notebooks"))
    from bdf_loader import load_bdf  # noqa: E402

    rows, sessions = [], []
    for pdir in sorted(d for d in (a.data / a.source).iterdir() if d.is_dir()):
        if a.participants and pdir.name not in a.participants:
            continue
        for mfile in sorted(pdir.glob("*_metadata.json")):
            m = json.loads(mfile.read_text())
            day = m["dataset_export"]["day"]
            seg = m["dataset_export"]["segments"].get("artefact")
            if not seg or not (pdir / seg["file"]).exists():
                continue
            print(f"-> {seg['file']}")
            raw, df, chans = load_bdf(pdir / seg["file"])
            fs = float(chans.loc[chans["bdf_label"] == "Fp1", "header_rate_hz"].iloc[0])
            t = df["time_s"].to_numpy() - float(df["time_s"].iloc[0])  # même origine que les indices de build_dataset
            x = (df["Fp1"].astype(float) + df["Fp2"].astype(float)) / 2
            del df
            session = f"{pdir.name}_{day}"
            onsets = [o for o, d in zip(raw.annotations.onset, raw.annotations.description) if "10000" in str(d)]
            info = {"participant_id": pdir.name, "day": day, "session": session,
                    "duree_s": round(float(t[-1]), 2),
                    "premier_10000_s": round(float(onsets[0]), 3) if onsets else np.nan,
                    "pct_manquant_Fp": round(100 * float(x.isna().mean()), 3)}
            info["traitee"] = bool(x.isna().mean() <= MAX_NAN)
            if not info["traitee"]:
                print(f"   {info['pct_manquant_Fp']} % de valeurs manquantes sur Fp1/Fp2 -> session non traitée")
                sessions.append(info)
                continue
            x = x.interpolate(limit_direction="both").to_numpy()
            x = sosfiltfilt(butter(2, [0.5, 15], "bp", fs=fs, output="sos"), x)
            for thr in SEUILS:
                pk, _ = find_peaks(x, prominence=thr, width=(0.05 * fs, 0.5 * fs), distance=int(0.2 * fs))
                info[f"n_{thr}uV"] = len(pk)
                rows += [{"participant_id": pdir.name, "day": day, "session": session,
                          "seuil_uV": thr, "t_s": round(float(t[i]), 3)} for i in pk]
            sessions.append(info)

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["participant_id", "day", "session", "seuil_uV", "t_s"]).to_csv(
        a.out / "blinks_fp.csv", index=False)
    s = pd.DataFrame(sessions)
    s.to_csv(a.out / "blinks_fp_sessions.csv", index=False)
    print(f"\n{len(s)} sessions, dont {int((~s['traitee']).sum())} non traitées -> {a.out / 'blinks_fp.csv'}")
    print(s.drop(columns=["day"]).to_string(index=False))


if __name__ == "__main__":
    main()
