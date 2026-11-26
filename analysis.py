"""Analyses complémentaires de l'équipe 19, à lancer après features.py et evaluate.py.

Produit, dans --out :
  - auc_<source>.csv           AUC intra-participant de chaque mesure, par type d'artefact (Q2)
  - plafond.csv                rappel d'un seuil individuel « parfait » (réglé sur le repos de la personne testée)
                               pour chaque mesure, et d'une règle « ou » sur 3 signatures (Q1/Q2)
  - effet_ICA.csv              AUC avant ICA (--no-ica) vs après ICA (--ica), mêmes participants (Q4)
  - canaux_defectueux.txt      statistiques des canaux exclus par --bad-auto (Q3)
  - premiere_fenetre.csv       amplitude médiane selon la position de la fenêtre dans la consigne
  - G1_calibration_par_phase.png   rappel à ~95 % de spécificité selon la phase de calibration (sorties d'evaluate.py)
  - G2_effet_ICA.png           AUC de l'amplitude avant/après ICA par type d'artefact
  - resume.txt                 les chiffres clés

Usage (noms de sources = suffixes des fichiers results/features_<SOURCE>.csv) :
  python analysis.py --results ./results --eval ./eval --out ./analysis \\
      --main CURATED_filtre_auto --no-ica CURATED_filtre --ica PREPROCESSED \\
      --bad ./db/bad_channels_CURATED_filtre_auto.csv
  --eval : dossier contenant les sorties d'evaluate.py nommées <SOURCE>_<calibration>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

EO = "Quiet rest, eyes open"
SHORT = {
    "Blink repeatedly": "Clignements",
    "Clench jaw": "Mâchoire",
    "Move eyes from right to left without moving the head": "Yeux G-D",
    "Move eyes up and down without moving the head": "Yeux H-B",
    "Swallow repeatedly": "Déglutition",
    "Tilt head up and down": "Tête H-B",
    "Turn head from left to right": "Tête G-D",
}
FEATS = ["ptp_p90", "ptp_max", "log_lowfreq_frontal", "log_highfreq", "kurtosis_max"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888"})


def auc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def artefact_block(df):
    a = df[df["task"] == "artefact"].copy()
    a["y"] = a["label"].ne(EO)
    return a


def auc_table(df):
    a = artefact_block(df)
    table = {}
    for lab, short in SHORT.items():
        sub = a[(a["label"] == lab) | (~a["y"])]
        table[short] = {f: np.nanmean([auc(g["y"], g[f]) for _, g in sub.groupby("participant_id") if g["y"].any()])
                        for f in FEATS if f in sub}
    return pd.DataFrame(table).T


def ceiling(df, spec=0.95):
    """Seuil individuel parfait : réglé sur le repos yeux ouverts DE LA PERSONNE TESTÉE (borne haute, pas une méthode)."""
    a = artefact_block(df)
    rows = []
    for f in ["ptp_p90", "log_lowfreq_frontal", "log_highfreq", "kurtosis_max"]:
        rec = [(g.loc[g["y"], f] > np.quantile(g.loc[~g["y"], f], spec)).mean() for _, g in a.groupby("participant_id")]
        rows.append({"regle": f"seuil individuel parfait : {f}", "rappel": np.mean(rec), "faux_positifs": 1 - spec})
    # Règle « ou » sur 3 signatures ; chaque seuil à 1 - (1-spec)/3 pour viser ~5 % de faux positifs au total
    q = 1 - (1 - spec) / 3
    rec, fp = [], []
    for _, g in a.groupby("participant_id"):
        flag = np.zeros(len(g), bool)
        for f in ["ptp_p90", "log_lowfreq_frontal", "log_highfreq"]:
            flag |= (g[f] > np.quantile(g.loc[~g["y"], f], q)).to_numpy()
        rec.append(flag[g["y"].to_numpy()].mean())
        fp.append(flag[~g["y"].to_numpy()].mean())
    rows.append({"regle": "règle « ou » parfaite (ptp_p90, basses fréq. frontales, hautes fréq.)",
                 "rappel": np.mean(rec), "faux_positifs": np.mean(fp)})
    return pd.DataFrame(rows)


def fig_calibration(eval_dir, source, out_png):
    phases = [("repos_sans_cligner", "Repos sans cligner"), ("yeux_ouverts", "Repos yeux ouverts"),
              ("yeux_fermes", "Repos yeux fermés")]
    meths = [("M0 seuil unique optimisé", "Meilleur seuil fixe", "#9aa0a6"),
             ("M1 calibré 10 s", "Calibré par personne (10 s)", "#8fb3ea"),
             ("M1 par canal 10 s", "Calibré par électrode (10 s)", "#2a6fdb")]
    avail = [(k, lab) for k, lab in phases if os.path.exists(os.path.join(eval_dir, f"{source}_{k}", "summary.csv"))]
    if not avail:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.25
    for j, (m, lab, c) in enumerate(meths):
        xs, ys, lo, hi = [], [], [], []
        for i, (k, _) in enumerate(avail):
            s = pd.read_csv(os.path.join(eval_dir, f"{source}_{k}", "summary.csv")).set_index("method")
            if m not in s.index:
                continue
            r = s.loc[m]
            xs.append(i + (j - 1) * w)
            ys.append(r["recall_mean"] * 100)
            lo.append((r["recall_mean"] - r["recall_ci_low"]) * 100)
            hi.append((r["recall_ci_high"] - r["recall_mean"]) * 100)
        ax.bar(xs, ys, width=w * 0.9, color=c, label=lab, zorder=3)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#333", capsize=3, lw=1, zorder=4)
    labels = []
    for k, lab in avail:
        s = pd.read_csv(os.path.join(eval_dir, f"{source}_{k}", "summary.csv")).set_index("method")
        n = int(s.loc["M1 par canal 10 s", "n_participants"]) if "M1 par canal 10 s" in s.index else None
        labels.append(f"{lab}\n(n = {n})" if n else lab)
    ax.set_xticks(range(len(avail)), labels)
    ax.set_ylabel("Artefacts détectés (%)\nen gardant ~95 % du repos")
    ax.set_ylim(0, 60)
    ax.grid(axis="y", color="#eee", zorder=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Rappel à ~95 % de spécificité selon la phase de calibration", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def fig_ica(before, after, out_png):
    order = ["Yeux G-D", "Clignements", "Yeux H-B", "Déglutition", "Mâchoire", "Tête H-B", "Tête G-D"]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for i, t in enumerate(order):
        a, b = before.loc[t, "ptp_p90"], after.loc[t, "ptp_p90"]
        ax.plot([a, b], [i, i], color="#bbb", lw=2, zorder=1)
        ax.scatter(a, i, color="#9aa0a6", s=50, zorder=2, label="Avant ICA (filtré comme HABS)" if i == 0 else None)
        ax.scatter(b, i, color="#2a6fdb", s=50, zorder=3, label="Après ICA (PREPROCESSED)" if i == 0 else None)
        ax.text(max(a, b) + 0.015, i, f"{b - a:+.2f}", va="center", fontsize=8.5, color="#333")
    ax.axvline(0.5, color="#c0392b", lw=1, ls=":")
    ax.text(0.505, -0.75, "hasard", fontsize=8, color="#c0392b")
    ax.set_ylim(-1, 6.6)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0.38, 1.0)
    ax.set_xlabel("AUC de l'amplitude (ptp_p90), intra-participant")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax.grid(axis="x", color="#eee", zorder=0)
    ax.set_title("Effet de l'ICA de HABS sur la détectabilité de chaque type d'artefact", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./results")
    ap.add_argument("--eval", default=None, help="dossier des sorties d'evaluate.py (<SOURCE>_<calibration>)")
    ap.add_argument("--out", default="./analysis")
    ap.add_argument("--main", default="CURATED_filtre_auto")
    ap.add_argument("--no-ica", default="CURATED_filtre")
    ap.add_argument("--ica", default="PREPROCESSED")
    ap.add_argument("--bad", default=None, help="db/bad_channels_<SOURCE>.csv produit par --bad-auto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def load(src):
        p = os.path.join(args.results, f"features_{src}.csv")
        return pd.read_csv(p) if os.path.exists(p) else None

    main_df = load(args.main)
    if main_df is None:
        raise SystemExit(f"features_{args.main}.csv introuvable dans {args.results}")
    n_part = artefact_block(main_df)["participant_id"].nunique()
    lines.append(f"Source principale : {args.main} ({n_part} participants avec bloc artefact)")

    # Q2 : signatures par type d'artefact
    for src in [args.main, args.no_ica, args.ica]:
        df = load(src)
        if df is not None:
            auc_table(df).round(3).to_csv(os.path.join(args.out, f"auc_{src}.csv"))
    t = auc_table(main_df)
    lines.append("\nAUC intra-participant (source principale) :\n" + t.round(2).to_string())

    # Plafond
    c = ceiling(main_df)
    c.to_csv(os.path.join(args.out, "plafond.csv"), index=False)
    lines.append("\nPlafonds (seuils individuels parfaits, ~95 % de spécificité) :\n" + c.round(3).to_string(index=False))

    # Q4 : effet de l'ICA sur les mêmes participants
    b_df, a_df = load(args.no_ica), load(args.ica)
    if b_df is not None and a_df is not None:
        common = set(artefact_block(b_df)["participant_id"]) & set(artefact_block(a_df)["participant_id"])
        before = auc_table(b_df[b_df["participant_id"].isin(common)])
        after = auc_table(a_df[a_df["participant_id"].isin(common)])
        eff = pd.concat({"avant_ICA": before["ptp_p90"], "apres_ICA": after["ptp_p90"],
                         "delta": after["ptp_p90"] - before["ptp_p90"]}, axis=1)
        eff.round(3).to_csv(os.path.join(args.out, "effet_ICA.csv"))
        fig_ica(before, after, os.path.join(args.out, "G2_effet_ICA.png"))
        lines.append(f"\nEffet de l'ICA ({len(common)} participants communs), AUC ptp_p90 :\n" + eff.round(2).to_string())

    # Q3 : canaux défectueux
    if args.bad and os.path.exists(args.bad):
        bad = pd.read_csv(args.bad)
        per_sess = bad.groupby(["participant_id", "day"]).size()
        n_sess = main_df.groupby(["participant_id", "day"]).ngroups
        noisy = bad[bad["ratio_to_median"] > 5]
        frontal = noisy["channel"].str.match(r"^(Fp|AF|F\d|Fz)").mean() if len(noisy) else np.nan
        txt = (f"Sessions avec au moins un canal exclu : {len(per_sess)} / {n_sess}\n"
               f"Canaux exclus par session : médiane {per_sess.median():.0f}, max {per_sess.max() if len(per_sess) else 0}\n"
               f"Canaux plats : {(bad['ratio_to_median'] < 0.1).sum()} | bruités : {len(noisy)} "
               f"(dont {frontal:.0%} frontaux)\n"
               f"Canaux les plus souvent exclus : {bad['channel'].value_counts().head(8).to_dict()}")
        open(os.path.join(args.out, "canaux_defectueux.txt"), "w").write(txt)
        lines.append("\nCanaux défectueux :\n" + txt)

    # Position de la fenêtre dans la consigne (temps de réaction)
    art = artefact_block(main_df)
    art = art[art["y"]].copy()
    art["position"] = art.groupby(["participant_id", "day", "marker_id", "label"])["t_start_s"].rank(method="first")
    pos = art.groupby("position")["ptp_p90"].median().round(1)
    pos.to_csv(os.path.join(args.out, "premiere_fenetre.csv"))
    lines.append("\nAmplitude médiane (ptp_p90) selon la position de la fenêtre dans la consigne :\n" + pos.to_string())

    # G1 : à partir des sorties d'evaluate.py
    if args.eval and fig_calibration(args.eval, args.main, os.path.join(args.out, "G1_calibration_par_phase.png")):
        lines.append("\nFigure G1 écrite (calibration par phase).")

    open(os.path.join(args.out, "resume.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nFichiers écrits dans {args.out}")


if __name__ == "__main__":
    main()
