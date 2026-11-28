"""Figures du rapport (protocole v2.1, résultat final sur 222 participants).

Fig. 1 : gain de la calibration selon ce qu'elle contient (toutes les fenêtres, ou seulement celles sans clignement),
         pour les participants avec et sans repos propre. Nettoyage du repos 2 à 50 µV (jugement de la comparaison
         principale). Source : results/explo_calib_propre/par_participant.csv.
Fig. 2 : seuil qui garde 95 % du repos de chaque participant, et la règle des 100 µV.
         Source : final/results/features_CURATED_filtre_auto.csv (repos 2, non nettoyé, score ptp_p90).
Fig. 3 : décalage du regard par rapport à l'EEG au fil du bloc artefact (droites de recalage).
         Source : out/recalage_lineaire.csv.

Usage : python make_figures.py   (dans le dossier du projet) -> results/figures/
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import evaluate_v21 as ev

OUT = "results/figures"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#555555"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100})


def boot(v, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    b = np.random.default_rng(seed).choice(v, (5000, len(v))).mean(1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(v)


def fig1():
    d = pd.read_csv("results/explo_calib_propre/par_participant.csv")
    d = d[d["nettoyage"].astype(str) == "50"]
    m0 = d[d["method"] == ev.M0_OPT].set_index("participant_id")
    heavy = set(m0.index[m0["n_neg"] < ev.MIN_NEG])
    calibs = [("A 30 s par électrode", "30 s,\ntoutes les fenêtres\n(comparaison principale)"),
              ("A propre 30 s par électrode", "30 s,\nfenêtres sans clignement"),
              ("A propre 60 s par électrode", "60 s,\nfenêtres sans clignement")]
    groups = [("Tous", lambda i: np.ones(len(i), bool), GREY),
              ("Avec repos propre", lambda i: ~i.isin(heavy), BLUE),
              ("Sans repos propre (clignent beaucoup)", lambda i: i.isin(heavy), ORANGE)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axhline(0, color="#999999", lw=1)
    off = {0: -0.22, 1: 0, 2: 0.22}
    lows, highs = [], []
    print("Fig. 1 (points, IC 95 %, n) :")
    for x, (meth, lab) in enumerate(calibs):
        s = d[d["method"] == meth].set_index("participant_id")["sens_fenetre"]
        for k, (gname, sel, col) in enumerate(groups):
            idx = s.index[sel(s.index)]
            diff = (s.loc[idx] - m0["sens_fenetre"].reindex(idx)) * 100
            m, lo, hi, n = boot(diff)
            lows.append(lo); highs.append(hi)
            ax.errorbar(x + off[k], m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=8, lw=2, capsize=0,
                        label=gname if x == 0 else None, zorder=3)
            ax.annotate(f"{m:+.1f}", (x + off[k], hi), textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8.5, color=TEXT)
            ax.annotate(f"n={n}", (x + off[k], lo), textcoords="offset points", xytext=(0, -13),
                        ha="center", fontsize=7.5, color=TEXT2)
            print(f"  {meth:30s} {gname:38s} {m:+.1f} [{lo:+.1f} ; {hi:+.1f}] n={n}")
    ax.set_ylim(min(lows) - 6, max(highs) + 5)  # place pour les étiquettes n= et les valeurs
    ax.set_xticks(range(3), [c[1] for c in calibs])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Gain de sensibilité vs meilleur seuil fixe\n(points, IC 95 %)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Calibrer sur un repos sans clignement inverse le résultat", loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, "Calibration par électrode sur le repos 1 ; repos 2 nettoyé des clignements (Fp1/Fp2, 50 µV) ; "
             "95 % de spécificité.\nGroupes 2 et 3 (fenêtres sans clignement) : analyse décidée après coup.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/fig1_calibration_sans_clignement.png", dpi=220)
    plt.close(fig)


def fig2():
    raw = pd.read_csv("final/results/features_CURATED_filtre_auto.csv")
    raw["score_raw"] = raw["ptp_p90"]
    df = ev.label_windows(raw)
    r2 = df[df["kind"] == "repos2"]
    thr = r2.groupby("participant_id")["score_raw"].quantile(0.95)
    rej = (r2["score_raw"] > 100).mean() * 100
    print(f"Fig. 2 : seuil individuel médian {thr.median():.0f} µV (min {thr.min():.0f}, max {thr.max():.0f}) ; "
          f"10e-90e percentiles {thr.quantile(0.1):.0f}-{thr.quantile(0.9):.0f} µV ; {(thr > 2000).sum()} participants > 2000 µV ; "
          f"100 µV rejette {rej:.1f} % du repos 2 ; {(thr < 100).mean() * 100:.0f} % des participants ont un seuil < 100 µV")
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bins = np.logspace(np.log10(max(thr.min() * 0.9, 10)), np.log10(thr.max() * 1.1), 30)
    ax.hist(thr, bins=bins, color=BLUE, edgecolor="white", linewidth=1.5)
    ax.set_xscale("log")
    ticks = [t for t in (20, 50, 100, 200, 500, 1000, 2000, 5000) if bins[0] <= t <= bins[-1]]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.axvline(100, color=ORANGE, lw=2)
    ax.axvline(thr.median(), color=TEXT2, lw=1, ls=":")
    top = ax.get_ylim()[1]
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)
    ax.annotate(f"Règle des 100 µV :\njette {rej:.0f} % du repos", (100, top * 0.95), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=TEXT, bbox=box)
    ax.annotate(f"Médiane : {thr.median():.0f} µV", (thr.median(), top * (0.95 if thr.median() > 100 else 0.7)),
                xytext=(6, 0),
                textcoords="offset points", ha="left", va="top", fontsize=9, color=TEXT, bbox=box)
    ax.set_xlabel("Seuil qui garde 95 % du repos du participant (µV crête-à-crête, échelle log)")
    ax.set_ylabel("Participants")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    q10, q90 = thr.quantile(0.1), thr.quantile(0.9)
    ax.set_title(f"Pour 80 % des participants, le bon seuil va de {q10:.0f} à {q90:.0f} µV", loc="left",
                 fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, f"Repos yeux ouverts (repos 2 du bloc artefact, non nettoyé), filtre de HABS, score ptp_p90, "
             f"{thr.size} participants.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT}/fig2_seuils_individuels.png", dpi=220)
    plt.close(fig)


def fig3():
    rc = pd.read_csv("out/recalage_lineaire.csv")
    rc = rc[rc["garde"].astype(str) == "True"]
    t = np.linspace(0, 215, 100)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.axhline(0, color="#999999", lw=1)
    labels = []
    for _, r in rc.sort_values("a").iterrows():
        exc = r["P"] == "P029"
        y = r["a"] + r["b"] * t
        ax.plot(t, y, color=ORANGE if exc else BLUE, lw=2, ls="--" if exc else "-", alpha=1 if exc else 0.8)
        if labels and abs(labels[-1][1] - y[0]) < 0.4:  # étiquettes trop proches : regroupées
            labels[-1] = (labels[-1][0] + ", " + r["P"], labels[-1][1])
        else:
            labels.append((r["P"], y[0]))
    for name, y0 in labels:
        ax.annotate(name, (0, y0), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=7.5, color=TEXT2)
    ax.set_xlim(-45, 220)
    ax.set_xlabel("Temps dans le bloc artefact (s)")
    ax.set_ylabel("Retard du regard sur l'EEG (s)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Le regard est juste à la fin du bloc, mais en retard jusqu'à 9 s au début", loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, "Droites de recalage (gaze_x contre F10-F9, fenêtres de 20 s), 8 participants recalés. "
             "En pointillé : P029, exception. Données lues avec bdf_loader.py.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT}/fig3_decalage_regard.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig1()
    fig2()
    fig3()
    print(f"Figures écrites dans {OUT}")
