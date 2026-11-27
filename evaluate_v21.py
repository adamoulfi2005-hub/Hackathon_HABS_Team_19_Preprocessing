"""Protocole d'évaluation v2.1 (partie 2 du document de référence, fixée le 27/11 avant tout calcul).

Question : une calibration individuelle courte améliore-t-elle la détection des artefacts par seuillage
crête-à-crête, par rapport à un seuil fixe ?

Principe : ce qui sert à régler l'alarme ne sert jamais à la juger.

Bloc artefact : repos 1 (60 s) | 7 consignes de 5 s | repos 2 (60 s).
  - positifs    : fenêtres des consignes, sauf celles qui commencent dans la 1re seconde (départ en retard),
                  pour TOUTES les consignes -> 5 fenêtres par consigne
  - négatifs    : repos 2, nettoyé des clignements (variantes ci-dessous), ou non nettoyé
  - calibration : test A = début du repos 1 (5 à 60 s, jamais nettoyé)
                  test B = repos sans cligner (10002) du resting-state, 10 et 30 premières s, même jour / autre jour
                  (variante C retirée : le resting-state ne contient que 30 s sans cligner et 60 s yeux fermés,
                  donc C sans les yeux fermés = B)
Variantes de nettoyage du repos 2 :
  sans | 35, 50, 75 = détecteur Fp1/Fp2 à ce seuil (µV) | oeil_8 = clignements de l'eye-tracker recalé
  (seuls les participants recalés) | 50_8 = détecteur Fp1/Fp2 à 50 µV sur ces mêmes participants
  Un participant qui garde moins de 20 fenêtres de repos 2 ne sert plus au seuil ni aux fausses alarmes, mais reste
  testé en sensibilité (correction du 27/11 après le test local).
Méthodes (score = ptp_p90 de features.py) :
  M0 fixe 100 µV | M0 seuil unique (appris sur les autres participants)
  M1 global (score normalisé par la médiane/MAD de la calibration)
  M1 par électrode (chaque électrode normalisée par sa calibration, puis 90e percentile des électrodes)
Seuils appris à 95 % de spécificité sur les négatifs des AUTRES participants (leave-one-participant-out).
Mesure par essai : une consigne est détectée si au moins une de ses 5 fenêtres l'est ; spécificité par essai
mesurée sur des pseudo-essais découpés dans le repos 2 (blocs de 5 s, fenêtres commençant de 1 à 3 s dans le
bloc : 5 fenêtres, toutes conservées par le nettoyage), comme les vrais essais.

Comparaison principale (ne change plus) : test A, M1 par électrode 30 s contre M0 seuil unique,
sensibilité par fenêtre, nettoyage Fp1/Fp2 à 50 µV.

Usage
  python evaluate_v21.py --features results/features_CURATED_filtre_auto.csv \
      --ptp-channels results/ptp_channels_CURATED_filtre_auto.npz \
      --blinks db/blinks_fp.csv --blinks-oeil db/blinks_oeil.csv --out results/v21
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore", category=RuntimeWarning)

WIN = 2.0
ALPHA = 0.05
MIN_NEG = 20
REST_OPEN = "Quiet rest, eyes open"
NOBLINK = "Quiet rest without blinking or moving"
CLOSED = "Quiet rest, eyes closed"
BLINK = "Blink repeatedly"
SHORT = {
    "Blink repeatedly": "Clignements",
    "Clench jaw": "Mâchoire serrée",
    "Move eyes from right to left without moving the head": "Yeux gauche-droite",
    "Move eyes up and down without moving the head": "Yeux haut-bas",
    "Swallow repeatedly": "Déglutition",
    "Tilt head up and down": "Tête haut-bas",
    "Turn head from left to right": "Tête gauche-droite",
}
DURATIONS_A = [5, 10, 20, 30, 60]
VARIANTS = ["sans", "35", "50", "75", "oeil_8", "50_8"]
MAIN_VARIANT = "50"
M0_FIXED, M0_OPT = "M0 fixe 100 µV", "M0 seuil unique"
MAIN_METHOD = "A 30 s par électrode"
BLINK_MARGIN = 0.25  # s : une fenêtre est contaminée si un pic de clignement tombe dans [début-0,25 ; fin+0,25]


# ---------------------------------------------------------------- utilitaires
def roc_auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bootstrap_ci(values, n_boot=5000, seed=0):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    boots = np.random.default_rng(seed).choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def n_blinks_in(bt, start, stop):
    return np.searchsorted(bt, stop, "right") - np.searchsorted(bt, start, "left")


# ---------------------------------------------------------------- étiquetage
def label_windows(df):
    df = df.copy().reset_index(drop=True)
    df["session"] = df["participant_id"].astype(str) + "_" + df["day"].astype(str)
    df["kind"] = "autre"
    art = df["task"] == "artefact"
    cons = art & (df["label"] != REST_OPEN)
    df.loc[cons, "kind"] = "artefact"
    first_cons = df["session"].map(df[cons].groupby("session")["t_start_s"].min())
    rest = art & (df["label"] == REST_OPEN)
    df.loc[rest & (df["t_start_s"] < first_cons), "kind"] = "repos1"
    df.loc[rest & (df["t_start_s"] > first_cons), "kind"] = "repos2"
    rs = df["task"] == "resting-state"
    df.loc[rs, "kind"] = "resting"
    df.loc[rs & (df["label"] == NOBLINK), "kind"] = "sans_cligner"

    # Essais : une consigne = (session, marker_id) ; 1re seconde exclue pour toutes les consignes
    df["trial"] = np.where(cons, df["session"] + "_" + df["marker_id"].astype(str), "")
    start = df[cons].groupby("trial")["t_start_s"].transform("min")
    df.loc[cons, "t_in_trial"] = df.loc[cons, "t_start_s"] - start
    df.loc[cons & (df["t_in_trial"] < 1 - 1e-9), "kind"] = "exclue_1re_seconde"

    df["t_rel"] = np.nan
    for k in ["repos1", "repos2", "sans_cligner"]:
        m = df["kind"] == k
        df.loc[m, "t_rel"] = df.loc[m, "t_start_s"] - df[m].groupby("session")["t_start_s"].transform("min")
    return df


# ---------------------------------------------------------------- nettoyage
def contaminated(df, idx, times):
    f = pd.Series(False, index=idx)
    for s, ix in df.loc[idx].groupby("session").groups.items():
        bt = times.get(s, np.array([]))
        t0 = df.loc[ix, "t_start_s"].to_numpy()
        f.loc[ix] = n_blinks_in(bt, t0 - BLINK_MARGIN, t0 + WIN + BLINK_MARGIN) > 0
    return f


def blink_flags(df, fp, fp_ok, oeil, oeil_ok):
    """Pour chaque variante : True = fenêtre du repos 2 retirée.
    Renvoie aussi, par variante, les participants hors sous-groupe (variantes « 8 recalés ») et ceux qui gardent
    moins de MIN_NEG négatifs propres (correction du 27/11 après le test local : testés en sensibilité quand même)."""
    r2 = df.index[df["kind"] == "repos2"]
    sess = df.loc[r2, "session"]
    flags, subset, lowneg = {}, {}, {}
    for v in VARIANTS:
        f = pd.Series(False, index=df.index)
        if v in ("35", "50", "75", "50_8"):
            thr = 50 if v == "50_8" else int(v)
            b = fp[fp["seuil_uV"].astype(str) == str(thr)]
            f.loc[r2] = contaminated(df, r2, {s: np.sort(g["t_s"].to_numpy()) for s, g in b.groupby("session")})
            f.loc[r2[~sess.isin(fp_ok)]] = True  # session non traitée -> repos 2 inutilisable
        if v in ("oeil_8", "50_8"):
            if oeil is None:
                f.loc[r2] = True
            else:
                if v == "oeil_8":
                    f.loc[r2] = contaminated(df, r2, {s: np.sort(g["t_s"].to_numpy()) for s, g in oeil.groupby("session")})
                f.loc[r2[~sess.isin(oeil_ok)]] = True  # participant non recalé
        subset[v] = set()
        if v in ("oeil_8", "50_8"):  # variantes définies sur les seuls participants recalés
            recal = set(df.loc[df["session"].isin(oeil_ok), "participant_id"])
            subset[v] = set(df.loc[r2, "participant_id"]) - recal
        left = (~f.loc[r2]).groupby(df.loc[r2, "participant_id"]).sum()
        # Moins de MIN_NEG négatifs propres : le participant ne sert plus au seuil ni aux fausses alarmes,
        # mais reste testé en sensibilité (son seuil vient des autres, sa calibration du repos 1)
        lowneg[v] = set(left.index[left < MIN_NEG]) - subset[v]
        f.loc[r2[df.loc[r2, "participant_id"].isin(lowneg[v] | subset[v])]] = True
        flags[v] = f
    return flags, subset, lowneg


# ---------------------------------------------------------------- calibration
def calib_windows(df, src, D=None, jour="meme"):
    """Fenêtres de calibration pour chaque session du bloc artefact -> {session: index}."""
    out = {}
    for s, g in df[df["kind"] == "artefact"].groupby("session"):
        p, day = g["participant_id"].iloc[0], g["day"].iloc[0]
        if src == "A":
            c = df[(df["session"] == s) & (df["kind"] == "repos1") & (df["t_rel"] + WIN <= D + 1e-9)]
        else:
            if src == "B":
                c = df[(df["kind"] == "sans_cligner") & (df["participant_id"] == p)]
                c = c[c["t_rel"] + WIN <= D + 1e-9]
            else:  # C : resting-state sauf yeux fermés
                c = df[df["kind"].isin(["resting", "sans_cligner"]) & (df["label"] != CLOSED) & (df["participant_id"] == p)]
            c = c[c["day"] == day] if jour == "meme" else c[c["day"] != day]
        if len(c) >= 3:
            out[s] = c.index.to_numpy()
    return out


def add_calibrated(df, P, name, cal):
    """Ajoute deux scores : global (ptp_p90 normalisé) et par électrode."""
    zg, ze = np.full(len(df), np.nan), np.full(len(df), np.nan)
    sess = df["session"].to_numpy()
    score = df["score_raw"].to_numpy()
    for s, ci in cal.items():
        rows = np.flatnonzero(sess == s)
        x = score[ci]
        med = np.median(x)
        mad = max(1.4826 * np.median(np.abs(x - med)), 1e-6)
        zg[rows] = (score[rows] - med) / mad
        ref = P[ci]
        m = np.nanmedian(ref, axis=0)
        d = 1.4826 * np.nanmedian(np.abs(ref - m), axis=0)
        d = np.maximum(d, 0.25 * np.nanmedian(d))  # plancher : électrode presque plate pendant la calibration
        ze[rows] = np.nanpercentile((P[rows] - m) / d, 90, axis=1)
    df[f"{name} global"] = zg
    df[f"{name} par électrode"] = ze
    print(f"  {name} : {len(cal)} sessions calibrées")
    return [(f"{name} global", f"{name} global", None), (f"{name} par électrode", f"{name} par électrode", None)]


# ---------------------------------------------------------------- évaluation
def pseudo_trials(df, keep):
    """Pseudo-essais dans le repos 2 : blocs de 5 s, fenêtres commençant de 1 à 3 s dans le bloc (5 fenêtres)."""
    r = df[df["kind"] == "repos2"].copy()
    r["bloc"] = np.floor(r["t_rel"] / 5 + 1e-9).astype(int)
    off = r["t_rel"] - 5 * r["bloc"]
    r = r[(off >= 1 - 1e-9) & (off <= 3 + 1e-9)]
    r["garde"] = keep.loc[r.index]
    g = r.groupby(["session", "bloc"])
    r = r[g["garde"].transform("all") & (g["garde"].transform("size") == 5)]
    return r["session"] + "_bloc" + r["bloc"].astype(str)


def evaluate(df, methods, flags, subset):
    parts_all = sorted(df.loc[df["kind"] == "artefact", "participant_id"].unique())
    pos = df["kind"] == "artefact"
    trial_pos_p = df.loc[pos].groupby("trial")["participant_id"].first()
    trial_lab = df.loc[pos].groupby("trial")["label"].first()
    rows, type_rows = [], []
    for v in VARIANTS:
        parts = [p for p in parts_all if p not in subset[v]]
        neg = (df["kind"] == "repos2") & ~flags[v]
        pt = pseudo_trials(df, ~flags[v])
        trial_neg_p = df.loc[pt.index].groupby(pt)["participant_id"].first()
        in_var = df["participant_id"].isin(parts)
        for name, col, fixed in methods:
            s = df[col]
            trial_pos = s[pos].groupby(df.loc[pos, "trial"]).max()
            trial_neg = s.loc[pt.index].groupby(pt).max()
            for p in parts:
                tr = in_var & (df["participant_id"] != p)
                neg_train = s[neg & tr].dropna()
                tneg_train = trial_neg[trial_neg_p.isin(parts) & (trial_neg_p != p)].dropna()
                if fixed is not None:
                    thr = thr_t = fixed
                else:
                    if neg_train.empty or tneg_train.empty:
                        continue
                    thr = np.quantile(neg_train, 1 - ALPHA)
                    thr_t = np.quantile(tneg_train, 1 - ALPHA)
                me = df["participant_id"] == p
                sp, sn = s[pos & me].dropna(), s[neg & me].dropna()
                tp, tn = trial_pos[trial_pos_p == p].dropna(), trial_neg[trial_neg_p == p].dropna()
                if sp.empty:
                    continue
                rows.append({
                    "nettoyage": v, "participant_id": p, "method": name, "seuil": thr, "seuil_essai": thr_t,
                    "sens_fenetre": (sp > thr).mean(), "fp_fenetre": (sn > thr).mean() if len(sn) else np.nan,
                    "sens_essai": (tp > thr_t).mean() if len(tp) else np.nan,
                    "fp_essai": (tn > thr_t).mean() if len(tn) else np.nan,
                    "auc_intra": roc_auc(np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn]),
                    "n_pos": len(sp), "n_neg": len(sn), "n_pseudo_essais": len(tn),
                })
                for lab, g in df.loc[sp.index].groupby("label"):
                    tl = tp[trial_lab.loc[tp.index] == lab]
                    type_rows.append({"nettoyage": v, "participant_id": p, "method": name,
                                      "type": SHORT.get(lab, lab), "sens_fenetre": (s[g.index] > thr).mean(),
                                      "sens_essai": (tl > thr_t).mean() if len(tl) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(type_rows)


def summarise(per, df, methods, flags, subset):
    out = []
    cols = {n: c for n, c, _ in methods}
    for (v, m), g in per.groupby(["nettoyage", "method"], sort=False):
        ref = per[(per["nettoyage"] == v) & (per["method"] == M0_OPT)].set_index("participant_id")
        gi = g.set_index("participant_id")
        row = {"nettoyage": v, "method": m, "n_participants": len(gi)}
        for metric in ["sens_fenetre", "fp_fenetre", "sens_essai", "fp_essai", "auc_intra"]:
            row[metric], row[f"{metric}_bas"], row[f"{metric}_haut"] = bootstrap_ci(gi[metric])
        common = gi.index.intersection(ref.index)
        for metric in ["sens_fenetre", "sens_essai"]:
            d = gi.loc[common, metric] - ref.loc[common, metric]
            row[f"diff_{metric}_vs_M0"], row[f"diff_{metric}_bas"], row[f"diff_{metric}_haut"] = bootstrap_ci(d)
        ok = ~df["participant_id"].isin(subset[v])
        sub = df[ok & ((df["kind"] == "artefact") | ((df["kind"] == "repos2") & ~flags[v]))]
        row["auc_poolee"] = roc_auc(sub["kind"] == "artefact", sub[cols[m]])
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- contrôles
def check_time_origin(df, sess):
    r1 = df[df["kind"] == "repos1"].groupby("session")["t_start_s"].min()
    art_sessions = set(df.loc[df["kind"] == "artefact", "session"])
    absent = sorted(art_sessions - set(sess["session"]))
    if absent:
        raise SystemExit(f"ARRÊT : sessions du bloc artefact absentes de blinks_fp_sessions.csv : {absent}")
    chk = sess.set_index("session")["premier_10000_s"].reindex(r1.index)
    ecart = (r1 - chk).abs()
    if ecart.notna().sum() == 0:
        raise SystemExit("ARRÊT : aucune session commune pour vérifier l'origine des temps")
    print(f"\nOrigine des temps : écart max entre fenêtres et marqueur 10000 = {ecart.max():.3f} s "
          f"(sur {ecart.notna().sum()} sessions)")
    if ecart.max() > 0.1:
        print(ecart.sort_values(ascending=False).head().to_string())
        raise SystemExit("ARRÊT : origines de temps différentes, le nettoyage serait décalé")


def check_blink_consigne(df, fp, fp_ok):
    """Contrôle du détecteur sur ce qu'on connaît : pendant « cligner », presque toutes les fenêtres
    devraient contenir un clignement (toutes les fenêtres de la consigne, 1re seconde comprise)."""
    b = fp[fp["seuil_uV"].astype(str) == "50"]
    times = {s: np.sort(g["t_s"].to_numpy()) for s, g in b.groupby("session")}
    w = df[(df["task"] == "artefact") & (df["label"] == BLINK) & df["session"].isin(fp_ok)]
    hit = [n_blinks_in(times.get(s, np.array([])), t, t + WIN) > 0 for s, t in zip(w["session"], w["t_start_s"])]
    rate = pd.Series(hit, index=w.index).groupby(w["participant_id"]).mean()
    print("\nContrôle du détecteur Fp1/Fp2 (50 µV) : part des fenêtres « cligner » qui contiennent un clignement")
    print(rate.round(2).to_string())
    bas = rate[rate < 0.5]
    if len(bas):
        print(f"ATTENTION : taux < 50 % pour {list(bas.index)} (polarité, électrode ?)")
    return rate


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--ptp-channels", required=True)
    ap.add_argument("--blinks", required=True, help="db/blinks_fp.csv (blinks_fp.py)")
    ap.add_argument("--blinks-oeil", default=None, help="db/blinks_oeil.csv (blinks_oeil.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", default="ptp_p90")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = pd.read_csv(args.features)
    raw["score_raw"] = raw[args.score]
    P = np.load(args.ptp_channels)["P"].astype(np.float64)
    if len(P) != len(raw):
        raise SystemExit("ptp_channels et features n'ont pas le même nombre de fenêtres")
    df = label_windows(raw)
    print(df["kind"].value_counts().to_string())

    fp = pd.read_csv(args.blinks)
    sess = pd.read_csv(os.path.join(os.path.dirname(args.blinks), "blinks_fp_sessions.csv"))
    check_time_origin(df, sess)
    fp_ok = sess.loc[sess["traitee"].astype(str) == "True", "session"].tolist()
    if len(fp_ok) < len(sess):
        print(f"Sessions non traitées par le détecteur (exclues des variantes nettoyées) : "
              f"{sorted(set(sess['session']) - set(fp_ok))}")
    rate = check_blink_consigne(df, fp, fp_ok)
    oeil, oeil_ok = None, []
    if args.blinks_oeil:
        oeil = pd.read_csv(args.blinks_oeil)
        oeil_ok = pd.read_csv(os.path.join(os.path.dirname(args.blinks_oeil), "blinks_oeil_sessions.csv"))["session"].tolist()
    flags, subset, lowneg = blink_flags(df, fp, fp_ok, oeil, oeil_ok)

    print("\nCalibrations :")
    methods = [(M0_FIXED, "score_raw", 100.0), (M0_OPT, "score_raw", None)]
    for D in DURATIONS_A:
        methods += add_calibrated(df, P, f"A {D} s", calib_windows(df, "A", D))
    for D in (10, 30):  # 10 s : contrôle face à l'ancien protocole (ajouté après le test local)
        for jour, lab in [("meme", "même jour"), ("autre", "autre jour")]:
            methods += add_calibrated(df, P, f"B {D} s {lab}", calib_windows(df, "B", D, jour))

    # Nettoyage : fenêtres de repos 2 restantes par participant et par variante
    r2 = df["kind"] == "repos2"
    left = pd.DataFrame({v: (~flags[v][r2]).groupby(df.loc[r2, "participant_id"]).sum() for v in VARIANTS})
    left["taux_cligner_detecte"] = rate
    left.to_csv(os.path.join(args.out, "nettoyage_par_participant.csv"))
    print(f"\nFenêtres de repos 2 restantes par participant (sous {MIN_NEG} : hors seuil et hors fausses alarmes) :")
    print(left.to_string())

    per, per_type = evaluate(df, methods, flags, subset)
    summary = summarise(per, df, methods, flags, subset)
    per.to_csv(os.path.join(args.out, "par_participant.csv"), index=False)
    per_type.to_csv(os.path.join(args.out, "par_type_par_participant.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "resume.csv"), index=False)
    (per_type.groupby(["nettoyage", "method", "type"])[["sens_fenetre", "sens_essai"]].mean().reset_index()
     .to_csv(os.path.join(args.out, "par_type.csv"), index=False))

    pd.set_option("display.width", 220)
    main_row = summary[(summary["nettoyage"] == MAIN_VARIANT) & (summary["method"] == MAIN_METHOD)]
    print("\n=== COMPARAISON PRINCIPALE (fixée à l'avance) ===")
    print(f"Test A, {MAIN_METHOD} contre {M0_OPT}, sensibilité par fenêtre, nettoyage Fp1/Fp2 {MAIN_VARIANT} µV :")
    if len(main_row):
        r = main_row.iloc[0]
        print(f"  différence = {100 * r['diff_sens_fenetre_vs_M0']:+.1f} points "
              f"[{100 * r['diff_sens_fenetre_bas']:+.1f} ; {100 * r['diff_sens_fenetre_haut']:+.1f}], "
              f"{int(r['n_participants'])} participants")
    cols = ["method", "n_participants", "sens_fenetre", "fp_fenetre", "diff_sens_fenetre_vs_M0",
            "diff_sens_fenetre_bas", "diff_sens_fenetre_haut", "sens_essai", "fp_essai",
            "diff_sens_essai_vs_M0", "auc_poolee"]
    for v in VARIANTS:
        print(f"\n=== Nettoyage : {v} ({len(subset[v])} hors sous-groupe ; {len(lowneg[v])} sans assez de négatifs "
              f"propres, testés en sensibilité seulement : {sorted(lowneg[v])}) ===")
        print(summary.loc[summary["nettoyage"] == v, cols].round(3).to_string(index=False))
    print(f"\nFichiers écrits dans {args.out}")


if __name__ == "__main__":
    main()
