"""Analyse du rapport final (PDF) : toutes les méthodes, dont la calibration sans clignement, dans une seule évaluation.

Reprend evaluate_v21.py (protocole fixé le 27/11) et explo_calib_propre.py (analyse exploratoire décidée après coup)
sans les modifier, et ajoute :
  - les calibrations « sans clignement » (30 et 60 s) évaluées avec toutes les variantes de nettoyage et par type ;
  - le seuil individuel de chaque participant (quantile 95 % de son repos 2, brut et sans clignement).
--corrige : contrôle de robustesse ; les fenêtres « repos yeux fermés » (10004) qui débordent à la fin du fichier
du bloc artefact ne sont plus comptées comme parasites.

Entrées : sorties de run_final.sh (dossier final/). Sorties : results/rapport/ (ou results/rapport_corrige/).
Usage : python analyse_rapport.py [--corrige]   (environ 8 min)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import evaluate_v21 as ev
import explo_calib_propre as ex

FEAT = "final/results/features_CURATED_filtre_auto.csv"
PTP = "final/results/ptp_channels_CURATED_filtre_auto.npz"
BLINKS = "final/db/blinks_fp.csv"
SESSIONS = "final/db/blinks_fp_sessions.csv"


def main():
    corrige = "--corrige" in sys.argv
    out = "results/rapport_corrige" if corrige else "results/rapport"
    os.makedirs(out, exist_ok=True)
    ev.VARIANTS = ["sans", "35", "50", "75"]  # après l'import d'explo_calib_propre, qui la réduit

    raw = pd.read_csv(FEAT)
    raw["score_raw"] = raw["ptp_p90"]
    P = np.load(PTP)["P"].astype(np.float64)
    df = ev.label_windows(raw)
    if corrige:
        m = (df["task"] == "artefact") & (df["label"] == ev.CLOSED)
        df.loc[m, "kind"] = "autre"
        df.loc[m, "trial"] = ""
        print(f"{int(m.sum())} fenêtres « yeux fermés » retirées des parasites")

    fp = pd.read_csv(BLINKS)
    sess = pd.read_csv(SESSIONS)
    fp_ok = sess.loc[sess["traitee"].astype(str) == "True", "session"].tolist()
    flags, subset, lowneg = ev.blink_flags(df, fp, fp_ok)

    b = fp[fp["seuil_uV"].astype(str) == "50"]
    times = {s: np.sort(g["t_s"].to_numpy()) for s, g in b.groupby("session")}
    r1 = df.index[(df["kind"] == "repos1") & df["session"].isin(fp_ok)]
    cont_r1 = ev.contaminated(df, r1, times)

    methods = [(ev.M0_FIXED, "score_raw", 100.0), (ev.M0_OPT, "score_raw", None)]
    for D in ev.DURATIONS_A:
        methods += ev.add_calibrated(df, P, f"A {D} s", ev.calib_windows(df, "A", D))
    for D in (10, 30):
        for jour, lab in [("meme", "même jour"), ("autre", "autre jour")]:
            methods += ev.add_calibrated(df, P, f"B {D} s {lab}", ev.calib_windows(df, "B", D, jour))
    methods += ev.add_calibrated(df, P, "A propre 30 s", ex.clean_calib(df, cont_r1, 30))
    methods += ev.add_calibrated(df, P, "A propre 60 s", ex.clean_calib(df, cont_r1, 60))

    per, per_type = ev.evaluate(df, methods, flags, subset)
    ev.summarise(per, df, methods, flags, subset).to_csv(f"{out}/resume.csv", index=False)
    per.to_csv(f"{out}/par_participant.csv", index=False)
    per_type.to_csv(f"{out}/par_type_par_participant.csv", index=False)
    with open(f"{out}/lowneg.json", "w") as f:
        json.dump({k: sorted(v) for k, v in lowneg.items()}, f)
    (~cont_r1).groupby(df.loc[r1, "participant_id"]).sum().rename("fenetres_propres").to_csv(
        f"{out}/fenetres_propres_repos1.csv")

    # Seuil individuel : quantile 95 % du repos 2 de chaque participant (brut, puis sans clignement)
    r2 = df[df["kind"] == "repos2"]
    r2["score_raw"].groupby(r2["participant_id"]).quantile(0.95).rename("seuil_uV").to_csv(
        f"{out}/seuils_individuels.csv")
    c = ev.contaminated(df, r2.index, times)
    cl = r2[~c.to_numpy()]
    n = cl.groupby("participant_id").size()
    q = cl["score_raw"].groupby(cl["participant_id"]).quantile(0.95)
    q[n >= ev.MIN_NEG].rename("seuil_uV").to_csv(f"{out}/seuils_individuels_nettoye.csv")
    print(f"Fichiers écrits dans {out}")


if __name__ == "__main__":
    main()
