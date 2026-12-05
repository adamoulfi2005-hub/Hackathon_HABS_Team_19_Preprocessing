"""Seuil fixe (M0) vs seuil calibré par participant (M1) pour détecter les artefacts EEG.

Question : sur des participants jamais vus, un seuil calibré sur quelques secondes de repos
de chaque personne détecte-t-il mieux les artefacts du bloc artefact que le seuil standard ?

Données (fenêtres de 2 s, produites par build_dataset.py puis features.py) :
  - positifs (y=1) : les consignes de mouvement du bloc artefact (cligner, mâchoire, yeux, tête...)
  - négatifs (y=0) : « Quiet rest, eyes open » du bloc artefact
  - calibration    : « Quiet rest without blinking or moving » du resting-state (jamais testé)
  - contrôle       : « Quiet rest, eyes closed » -> taux de faux positifs à part

Méthodes (score = amplitude crête-à-crête maximale sur les canaux, en µV) :
  - M0 fixe 100 µV      : la convention des praticiens
  - M0 seuil unique     : le meilleur seuil commun à tous, appris sur les autres participants
  - M1 calibré D s      : score normalisé par la médiane et la MAD des D premières secondes de repos
                          du participant ; seuil appris sur les autres participants
Les seuils appris visent 5 % de faux positifs sur les négatifs des participants d'entraînement.
Validation : leave-one-participant-out (on teste chaque participant avec un seuil appris sans lui).

Usage : python evaluate.py --features results/features_CURATED.csv --out results/CURATED_p90 --score ptp_p90
        (--score ptp_max = pire canal, sensible aux canaux défectueux ; ptp_p90 = 90e percentile des canaux)
"""
import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)  # canaux absents (NaN)
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

REST_OPEN = "Quiet rest, eyes open"
CALIB = "Quiet rest without blinking or moving"
CLOSED = "Quiet rest, eyes closed"
SHORT = {
    "Blink repeatedly": "Clignements",
    "Clench jaw": "Mâchoire serrée",
    "Move eyes from right to left without moving the head": "Yeux gauche-droite",
    "Move eyes up and down without moving the head": "Yeux haut-bas",
    "Swallow repeatedly": "Déglutition",
    "Tilt head up and down": "Tête haut-bas",
    "Turn head from left to right": "Tête gauche-droite",
}
M0_FIXED = "M0 fixe 100 µV"
M0_OPT = "M0 seuil unique optimisé"


# ---------------------------------------------------------------- utilitaires
def roc_auc(y, s):
    """Aire sous la courbe ROC (formule de Mann-Whitney)."""
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pr_curve(y, s):
    """Courbe précision-rappel et précision moyenne (aire sous la courbe PR)."""
    y = np.asarray(y, int)
    order = np.argsort(-np.asarray(s), kind="mergesort")
    tp = np.cumsum(y[order])
    fp = np.cumsum(1 - y[order])
    precision = tp / (tp + fp)
    recall = tp / max(y.sum(), 1)
    ap = np.sum(np.diff(np.concatenate([[0], recall])) * precision)
    return recall, precision, ap


def bootstrap_ci(values, n_boot=5000, seed=0):
    """Moyenne et IC 95 % par bootstrap sur les participants."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


# ---------------------------------------------------------------- préparation
CALIB_SOURCES = {  # d'où viennent les secondes de calibration de chaque personne
    "repos_sans_cligner": "calibration",  # resting-state, « Quiet rest without blinking or moving »
    "yeux_ouverts": "repos_ouvert",       # début du repos yeux ouverts du bloc artefact
    "yeux_fermes": "repos_ferme",         # début du repos yeux fermés du resting-state
}


def prepare(df, win, durations, calib_src="repos_sans_cligner", P=None):
    """Ajoute les scores calibrés z_D (et zc_D par canal si P est fourni) pour chaque durée D."""
    df = df.copy().reset_index(drop=True)
    df["session"] = df["participant_id"].astype(str) + "_" + df["day"].astype(str)
    df["kind"] = "autre"
    df.loc[(df["task"] == "artefact") & (df["label"] != REST_OPEN), "kind"] = "artefact"
    df.loc[(df["task"] == "artefact") & (df["label"] == REST_OPEN), "kind"] = "repos_ouvert"
    df.loc[df["label"] == CLOSED, "kind"] = "repos_ferme"
    df.loc[df["label"] == CALIB, "kind"] = "calibration"

    pool = df[df["kind"] == CALIB_SOURCES[calib_src]].copy()
    pool["t_rel"] = pool["t_start_s"] - pool.groupby("session")["t_start_s"].transform("min")
    # Les fenêtres de calibration ne sont jamais testées. On retire toute fenêtre qui COMMENCE avant max(D) :
    # avec un pas de 0,5 s, une fenêtre qui commence en D-1,5 s chevaucherait la calibration.
    # Mêmes fenêtres retirées pour toutes les méthodes (mêmes négatifs partout).
    max_d = max(float(d) for d in durations if d != "all")
    used = pool.index[pool["t_rel"] < max_d - 1e-9]
    df.loc[used, "kind"] = "calibration_utilisee"

    for D in durations:
        sub = pool if D == "all" else pool[pool["t_rel"] + win <= float(D) + 1e-9]
        stats = sub.groupby("session")["score_raw"].agg(
            med="median", mad=lambda x: 1.4826 * np.median(np.abs(x - np.median(x))), n="size")
        stats = stats[stats["n"] >= 3]
        med = df["session"].map(stats["med"])
        mad = df["session"].map(stats["mad"]).clip(lower=1e-6)
        df[f"z_{D}"] = (df["score_raw"] - med) / mad
        if P is not None:
            # Calibration PAR CANAL : chaque électrode est comparée à son propre niveau normal,
            # puis on garde l'électrode la plus anormale de la fenêtre
            zc = np.full(len(df), np.nan)
            for sess, g in sub.groupby("session"):
                if len(g) < 3:
                    continue
                ref = P[g.index.to_numpy()]
                m = np.nanmedian(ref, axis=0)
                d = 1.4826 * np.nanmedian(np.abs(ref - m), axis=0)
                # Plancher : un canal presque plat pendant la calibration (écart quasi nul) ferait exploser
                # son score au moindre mouvement. On impose au moins 1/4 de l'écart médian des canaux.
                d = np.maximum(d, 0.25 * np.nanmedian(d))
                rows = np.flatnonzero(df["session"].to_numpy() == sess)
                # Agrégat robuste (90e percentile des canaux), comme ptp_p90 : quelques canaux anormaux ne
                # suffisent pas à rejeter la fenêtre
                zc[rows] = np.nanpercentile((P[rows] - m) / d, 90, axis=1)
            df[f"zc_{D}"] = zc
    return df


def m1_name(D):
    return f"M1 calibré {D} s" if D != "all" else "M1 calibré (toute la phase)"


def methods_list(durations, per_channel=False):
    meths = [(M0_FIXED, "score_raw", 100.0), (M0_OPT, "score_raw", None)]
    meths += [(m1_name(D), f"z_{D}", None) for D in durations]
    if per_channel:
        meths += [(m1_name(D).replace("M1 calibré", "M1 par canal"), f"zc_{D}", None) for D in durations]
    return meths


# ---------------------------------------------------------------- évaluation
def evaluate(df, durations, alpha, per_channel=False, neg_kind="repos_ouvert"):
    participants = sorted(df["participant_id"].unique())
    demo = len(participants) < 2
    if demo:
        print("ATTENTION : 1 seul participant -> mode démo (seuils appris sur le participant testé lui-même)."
              " Les chiffres ne sont pas interprétables, seul le fonctionnement du pipeline est testé.")
    rows, type_rows = [], []
    for p in participants:
        train = df if demo else df[df["participant_id"] != p]
        test = df[df["participant_id"] == p]
        for name, col, fixed_thr in methods_list(durations, per_channel):
            neg_train = train.loc[train["kind"] == neg_kind, col].dropna()
            thr = fixed_thr if fixed_thr is not None else np.quantile(neg_train, 1 - alpha)
            t = test[test[col].notna()]
            if t.empty:
                continue
            pred = t[col] > thr
            art = t["kind"] == "artefact"
            rows.append({
                "participant_id": p, "method": name, "threshold": thr,
                "recall": pred[art].mean() if art.any() else np.nan,
                "fpr_eyes_open": pred[t["kind"] == "repos_ouvert"].mean() if (t["kind"] == "repos_ouvert").any() else np.nan,
                "fpr_eyes_closed": pred[t["kind"] == "repos_ferme"].mean() if (t["kind"] == "repos_ferme").any() else np.nan,
                # repos « sans cligner ni bouger » non utilisé pour calibrer : des négatifs propres
                "fpr_clean_rest": pred[t["kind"] == "calibration"].mean() if (t["kind"] == "calibration").any() else np.nan,
                "n_artefact": int(art.sum()), "n_rest_open": int((t["kind"] == "repos_ouvert").sum()),
            })
            for lab, g in t[art].groupby("label"):
                type_rows.append({"participant_id": p, "method": name,
                                  "artefact_type": SHORT.get(lab, lab), "recall": (g[col] > thr).mean()})
    return pd.DataFrame(rows), pd.DataFrame(type_rows), demo


def summarise(per_part):
    out = []
    ref = per_part[per_part["method"] == M0_OPT].set_index("participant_id")
    for m, g in per_part.groupby("method", sort=False):
        # On ne compte que les participants qui ont des parasites à détecter (bloc artefact)
        row = {"method": m, "n_participants": g.dropna(subset=["recall"])["participant_id"].nunique()}
        for metric in ["recall", "fpr_eyes_open", "fpr_eyes_closed", "fpr_clean_rest"]:
            mean, lo, hi = bootstrap_ci(g[metric])
            row[f"{metric}_mean"], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = mean, lo, hi
        # Différence appariée avec le meilleur seuil unique (même participant)
        gi = g.set_index("participant_id")
        common = gi.index.intersection(ref.index)
        diff = gi.loc[common, "recall"] - ref.loc[common, "recall"]
        d_mean, d_lo, d_hi = bootstrap_ci(diff)
        row["recall_diff_vs_M0opt"], row["diff_ci_low"], row["diff_ci_high"] = d_mean, d_lo, d_hi
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures
def fig_thresholds(df, alpha, path):
    """Fig. 1 : seuil qui donnerait 5 % de faux positifs, participant par participant."""
    own = df[df["kind"] == "repos_ouvert"].groupby("participant_id")["score_raw"].quantile(1 - alpha)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(own.values, bins=min(20, max(5, len(own))), color="#4C72B0", edgecolor="white")
    ax.axvline(100, color="#C44E52", lw=2, label="Convention : 100 µV")
    ax.set_xlabel("Seuil individuel à 5 % de faux positifs (µV)")
    ax.set_ylabel("Nombre de participants")
    ax.set_title("Un seul seuil pour tous ?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return own


def fig_pr(df, path, zcol):
    """Fig. 2 : courbes précision-rappel, toutes fenêtres poolées, M0 (brut) vs M1 (calibré)."""
    sub = df[df["kind"].isin(["artefact", "repos_ouvert"]) & df[zcol].notna()]
    y = (sub["kind"] == "artefact").values
    fig, ax = plt.subplots(figsize=(5, 4))
    res = {}
    for label, col, color in [("M0 : amplitude brute", "score_raw", "#C44E52"),
                              ("M1 : amplitude calibrée", zcol, "#4C72B0")]:
        rec, prec, ap = pr_curve(y, sub[col].values)
        auc = roc_auc(y, sub[col].values)
        res[label] = {"PR_AUC": ap, "ROC_AUC": auc}
        ax.plot(rec, prec, color=color, lw=2, label=f"{label} (PR-AUC {ap:.2f}, ROC-AUC {auc:.2f})")
    ax.set_xlabel("Rappel (artefacts détectés)")
    ax.set_ylabel("Précision")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Toutes fenêtres, tous participants")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return res


def fig_types(per_type, methods, path):
    """Fig. 3 : rappel moyen par type d'artefact et par méthode."""
    tab = (per_type[per_type["method"].isin(methods)]
           .groupby(["artefact_type", "method"])["recall"].mean().unstack()[methods])
    tab = tab.sort_values(methods[-1])
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(tab) + 1.5))
    im = ax.imshow(tab.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(methods)), [m.replace(" ", "\n", 1) for m in methods], fontsize=8)
    ax.set_yticks(range(len(tab)), tab.index)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Rappel")
    ax.set_title("Quels artefacts passent entre les mailles ?")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return tab


def fig_calibration(summary, durations, path):
    """Fig. 4 : rappel et faux positifs en fonction de la durée de calibration."""
    num = [d for d in durations if d != "all"]
    names = [m1_name(d) for d in num]
    s = summary.set_index("method")
    names = [n for n in names if n in s.index]
    if not names:
        return
    x = [float(n.split()[2]) for n in names]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for metric, color, lab in [("recall", "#4C72B0", "Rappel"), ("fpr_eyes_open", "#C44E52", "Faux positifs (yeux ouverts)")]:
        m = s.loc[names, f"{metric}_mean"].values
        lo = s.loc[names, f"{metric}_ci_low"].values
        hi = s.loc[names, f"{metric}_ci_high"].values
        ax.errorbar(x, m, yerr=[m - lo, hi - m], marker="o", color=color, capsize=3, label=f"M1 : {lab}")
        if M0_OPT in s.index:
            ax.axhline(s.loc[M0_OPT, f"{metric}_mean"], color=color, ls="--", lw=1, label=f"M0 seuil unique : {lab}")
    ax.set_xlabel("Secondes de repos utilisées pour calibrer")
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Combien de secondes de calibration suffisent ?")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=float, default=2.0, help="durée d'une fenêtre (s)")
    ap.add_argument("--alpha", type=float, default=0.05, help="taux de faux positifs visé")
    ap.add_argument("--durations", default="5,10,20,30", help="durées de calibration testées (s)")
    ap.add_argument("--calib", default="repos_sans_cligner", choices=list(CALIB_SOURCES),
                    help="phase utilisée pour calibrer chaque personne")
    ap.add_argument("--ptp-channels", default=None,
                    help="results/ptp_channels_<SOURCE>.npz (de features.py) : ajoute la calibration PAR CANAL")
    ap.add_argument("--negatives", default="yeux_ouverts", choices=["yeux_ouverts", "sans_cligner"],
                    help="fenêtres sur lesquelles on règle les seuils (5 %% de faux positifs). sans_cligner = "
                         "repos sans cligner non utilisé pour calibrer (négatifs propres, analyse de sensibilité ; "
                         "utiliser --durations 5,10 pour en laisser assez)")
    ap.add_argument("--score", default="ptp_max",
                    help="colonne de features.py utilisée comme score : ptp_max (pire canal) ou ptp_p90 (robuste)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    durations = [int(d) for d in args.durations.split(",")]
    raw = pd.read_csv(args.features)
    raw["score_raw"] = raw[args.score]
    P = None
    if args.ptp_channels:
        P = np.load(args.ptp_channels)["P"].astype(np.float64)
        if len(P) != len(raw):
            raise SystemExit("ptp_channels et features n'ont pas le même nombre de fenêtres")
    print(f"Score : {args.score} | calibration : {args.calib} | négatifs : {args.negatives} | par canal : {P is not None}")
    df = prepare(raw, args.win, durations, args.calib, P)
    last = durations[-1]

    n_sess = df["session"].nunique()
    n_cal = df.loc[df[f"z_{last}"].notna(), "session"].nunique()
    print(f"{df['participant_id'].nunique()} participant(s), {n_sess} session(s), "
          f"{n_cal} avec des données de calibration")
    print(df["kind"].value_counts().to_string())

    neg_kind = "repos_ouvert" if args.negatives == "yeux_ouverts" else "calibration"
    if (df["kind"] == neg_kind).sum() == 0:
        raise SystemExit("Aucune fenêtre négative disponible : réduire --durations (ex. 5,10)")
    per_part, per_type, demo = evaluate(df, durations, args.alpha, per_channel=P is not None, neg_kind=neg_kind)
    summary = summarise(per_part)
    per_part.to_csv(os.path.join(args.out, "metrics_by_participant.csv"), index=False)
    per_type.to_csv(os.path.join(args.out, "recall_by_type_by_participant.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    own = fig_thresholds(df, args.alpha, os.path.join(args.out, "fig1_seuils_individuels.png"))
    pooled = fig_pr(df, os.path.join(args.out, "fig2_courbes_PR.png"), f"z_{last}")
    type_methods = [M0_FIXED, M0_OPT, m1_name(last)]
    if P is not None:
        type_methods.append(m1_name(last).replace("M1 calibré", "M1 par canal"))
    type_tab = fig_types(per_type, type_methods, os.path.join(args.out, "fig3_rappel_par_type.png"))
    type_tab.to_csv(os.path.join(args.out, "recall_by_type.csv"))
    fig_calibration(summary, durations, os.path.join(args.out, "fig4_duree_calibration.png"))

    pd.set_option("display.width", 160)
    print("\n=== Résumé (moyenne sur participants, IC 95 % bootstrap) ===")
    cols = ["method", "n_participants", "recall_mean", "fpr_eyes_open_mean", "fpr_eyes_closed_mean", "fpr_clean_rest_mean",
            "recall_diff_vs_M0opt", "diff_ci_low", "diff_ci_high"]
    print(summary[cols].round(3).to_string(index=False))
    print("\n=== Fenêtres poolées ===")
    for k, v in pooled.items():
        print(f"{k}: ROC-AUC {v['ROC_AUC']:.3f} | PR-AUC {v['PR_AUC']:.3f}")
    print(f"\nSeuil individuel à {args.alpha:.0%} de FP : médiane {own.median():.0f} µV "
          f"(min {own.min():.0f}, max {own.max():.0f})")
    print("\n=== Rappel par type d'artefact ===")
    print(type_tab.round(2).to_string())
    if demo:
        print("\n(mode démo : relancer avec plusieurs participants pour des résultats interprétables)")
    print(f"\nFichiers écrits dans {args.out}")


if __name__ == "__main__":
    main()
