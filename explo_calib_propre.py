"""ANALYSE EXPLORATOIRE, DÉCIDÉE APRÈS LE RÉSULTAT FINAL (28/11) : calibrer sur un repos sans clignement.

Question : le −18,3 points des participants qui clignent beaucoup disparaît-il si la calibration ignore les
fenêtres du repos 1 qui contiennent un clignement (même détecteur Fp1/Fp2 à 50 µV, même marge que le nettoyage) ?
Tout le reste est identique à evaluate_v21.py (importé tel quel, non modifié) : négatifs = repos 2 nettoyé à 50 µV,
seuils appris sur les autres participants à 95 % de spécificité, sensibilité par fenêtre.

Nouvelles calibrations (test A, repos 1) :
  « A propre 30 s » : fenêtres sans clignement parmi celles des 30 premières secondes
  « A propre 60 s » : fenêtres sans clignement de tout le repos 1
  Au moins 3 fenêtres propres sont nécessaires ; sinon le participant n'est pas calibrable et sort de la méthode
  (on rapporte combien).

Usage (dans le dossier du projet) :
  python explo_calib_propre.py --features final/results/features_CURATED_filtre_auto.csv \
      --ptp-channels final/results/ptp_channels_CURATED_filtre_auto.npz \
      --blinks final/db/blinks_fp.csv --out results/explo_calib_propre | tee results/explo_calib_propre.txt
"""
import argparse
import os

import numpy as np
import pandas as pd

import evaluate_v21 as ev

ev.VARIANTS = ["sans", "50"]  # seulement la variante principale et la variante sans nettoyage


def clean_calib(df, contaminated_r1, D):
    out = {}
    for s, g in df[df["kind"] == "artefact"].groupby("session"):
        c = df[(df["session"] == s) & (df["kind"] == "repos1") & (df["t_rel"] + ev.WIN <= D + 1e-9)]
        c = c[~contaminated_r1.reindex(c.index, fill_value=True)]
        if len(c) >= 3:
            out[s] = c.index.to_numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--ptp-channels", required=True)
    ap.add_argument("--blinks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    raw = pd.read_csv(a.features)
    raw["score_raw"] = raw["ptp_p90"]
    P = np.load(a.ptp_channels)["P"].astype(np.float64)
    df = ev.label_windows(raw)
    fp = pd.read_csv(a.blinks)
    sess = pd.read_csv(os.path.join(os.path.dirname(a.blinks), "blinks_fp_sessions.csv"))
    ev.check_time_origin(df, sess)
    fp_ok = sess.loc[sess["traitee"].astype(str) == "True", "session"].tolist()
    flags, subset, lowneg = ev.blink_flags(df, fp, fp_ok, None, [])

    # Clignements dans le repos 1 (même détecteur, 50 µV, même marge que le nettoyage du repos 2)
    b = fp[fp["seuil_uV"].astype(str) == "50"]
    times = {s: np.sort(g["t_s"].to_numpy()) for s, g in b.groupby("session")}
    r1 = df.index[(df["kind"] == "repos1") & df["session"].isin(fp_ok)]
    cont_r1 = ev.contaminated(df, r1, times)

    print("Calibrations :")
    methods = [(ev.M0_FIXED, "score_raw", 100.0), (ev.M0_OPT, "score_raw", None)]
    methods += ev.add_calibrated(df, P, "A 30 s", ev.calib_windows(df, "A", 30))
    cal30, cal60 = clean_calib(df, cont_r1, 30), clean_calib(df, cont_r1, 60)
    methods += ev.add_calibrated(df, P, "A propre 30 s", cal30)
    methods += ev.add_calibrated(df, P, "A propre 60 s", cal60)

    per, _ = ev.evaluate(df, methods, flags, subset)
    summary = ev.summarise(per, df, methods, flags, subset)
    per.to_csv(os.path.join(a.out, "par_participant.csv"), index=False)
    summary.to_csv(os.path.join(a.out, "resume.csv"), index=False)

    # Fenêtres propres disponibles pour la calibration, selon le groupe
    n_clean = (~cont_r1).groupby(df.loc[r1, "participant_id"]).sum()
    heavy = lowneg["50"]
    print(f"\nFenêtres propres dans tout le repos 1 (sur 117) : médiane {n_clean.median():.0f} ; "
          f"participants qui clignent beaucoup : médiane {n_clean[n_clean.index.isin(heavy)].median():.0f}")

    pd.set_option("display.width", 220)
    cols = ["method", "n_participants", "sens_fenetre", "fp_fenetre", "diff_sens_fenetre_vs_M0",
            "diff_sens_fenetre_bas", "diff_sens_fenetre_haut", "auc_poolee"]
    for v in ev.VARIANTS:
        print(f"\n=== Nettoyage du repos 2 : {v} ===")
        print(summary.loc[summary["nettoyage"] == v, cols].round(3).to_string(index=False))

    print("\n=== Diagnostic par groupe (nettoyage 50 µV) : écart avec le meilleur seuil fixe, en points ===")
    rng = np.random.default_rng(0)
    x = per[per["nettoyage"] == "50"]
    m0 = x[x["method"] == ev.M0_OPT].set_index("participant_id")["sens_fenetre"]
    for m in ["A 30 s par électrode", "A propre 30 s par électrode", "A propre 60 s par électrode",
              "A propre 30 s global", "A propre 60 s global"]:
        s = x[x["method"] == m].set_index("participant_id")["sens_fenetre"]
        for nom, grp in [("avec repos propre", ~s.index.isin(heavy)), ("sans repos propre", s.index.isin(heavy))]:
            d = (s[grp] - m0.reindex(s[grp].index)).dropna().values
            if len(d) == 0:
                print(f"{m:30s} | {nom:18s} |   0 participant calibrable")
                continue
            bt = rng.choice(d, (5000, len(d))).mean(1)
            print(f"{m:30s} | {nom:18s} | {len(d):3d} participants | {100 * d.mean():+.1f} "
                  f"[{100 * np.percentile(bt, 2.5):+.1f} ; {100 * np.percentile(bt, 97.5):+.1f}]")
    print(f"\nFichiers écrits dans {a.out}")


if __name__ == "__main__":
    main()
