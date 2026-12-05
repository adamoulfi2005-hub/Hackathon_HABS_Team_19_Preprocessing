"""Figures 1 à 3 du rapport final (PDF, en anglais), à partir des sorties de analyse_rapport.py (results/rapport).
Usage : python figures_rapport.py   -> results/figures_rapport/fig1_groupes, fig2_types_seuils, fig3_duree (.pdf et .png)
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
import evaluate_v21 as ev
R = "results/rapport/"
OUT = "results/figures_rapport/"
os.makedirs(OUT, exist_ok=True)
RAW, CLEAN, FIX, LIGHT = "#D55E00", "#0072B2", "#555555", "#e6e6e6"
GALL, GCALM, GHEAVY = "#222222", "#009E73", "#CC79A7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999", "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222",
                     "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.6, "axes.axisbelow": True})
p = pd.read_csv(R + "par_participant.csv", dtype={"nettoyage": str})
heavy = set(json.load(open(R + "lowneg.json"))["50"])
def fr(x, sign=True): return (f"{x:+.1f}" if sign else f"{x:.1f}").replace("-", "−")
EN_TYPE = {"Clignements": "Blinks", "Déglutition": "Swallowing", "Mâchoire serrée": "Jaw clench",
           "Tête gauche-droite": "Head left-right", "Tête haut-bas": "Head up-down",
           "Yeux gauche-droite": "Eyes left-right", "Yeux haut-bas": "Eyes up-down"}
def diff(net, meth, sub=None):
    x = p[p.nettoyage == net]
    a = x[x.method == meth].set_index("participant_id").sens_fenetre
    b = x[x.method == ev.M0_OPT].set_index("participant_id").sens_fenetre
    c = a.index.intersection(b.index)
    if sub is not None: c = [i for i in c if sub(i)]
    m, lo, hi = ev.bootstrap_ci(a.loc[c] - b.loc[c]); return 100 * m, 100 * lo, 100 * hi, len(c)
log = []
# ---------- Figure 3 du rapport : durée de calibration x façon de juger
D = [5, 10, 20, 30, 60]
fig, ax = plt.subplots(figsize=(6.4, 2.75))
series = [("sans", "A {} s par électrode", D, RAW, "--", "o", -0.7, "Raw rest; blinks in rest 2 counted as normal"),
          ("50", "A {} s par électrode", D, RAW, "-", "o", 0, "Raw rest; blinks removed from rest 2 (main setting)"),
          ("50", "A propre {} s par électrode", [30, 60], CLEAN, "-", "s", 0.7, "Blink-free rest; blinks removed from rest 2 (exploratory)")]
for net, tpl, Ds, col, ls, mk, off, lab in series:
    v = np.array([diff(net, tpl.format(d))[:3] for d in Ds]); x = np.array(Ds) + off
    ax.plot(x, v[:, 0], ls=ls, marker=mk, color=col, ms=4.2, lw=1.5, label=lab, mfc=col if ls == "-" else "white", zorder=3)
    ax.vlines(x, v[:, 1], v[:, 2], color=col, lw=1.4, zorder=3)
    log.append((lab, [(d, *np.round(r, 1)) for d, r in zip(Ds, v)]))
ax.axhline(0, color="#777", lw=0.9)
ax.annotate("main comparison\n(pre-specified)", xy=(30, -5.8), xytext=(37, -17.5), fontsize=7, color="#333",
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.7))
ax.set_xticks(D); ax.set_xlim(2, 63); ax.set_ylim(-20, 22)
ax.set_xlabel("Calibration rest duration (s)"); ax.set_ylabel("Sensitivity difference vs\nbest fixed threshold (points)")
ax.legend(loc="upper center", bbox_to_anchor=(0.47, -0.25), fontsize=7, frameon=False, ncol=1, handlelength=2.6)
fig.tight_layout(); fig.savefig(OUT + "fig3_duree.pdf"); fig.savefig(OUT + "fig3_duree.png", dpi=200); plt.close(fig)
# ---------- Figure 1 du rapport : sous-groupes
G = [("Raw rest, 30 s\n(main comparison)", "A 30 s par électrode"),
     ("Blink-free rest, 30 s", "A propre 30 s par électrode"), ("Blink-free rest, 60 s", "A propre 60 s par électrode")]
grp = [("All", None, GALL, "o"), ("Clean rest", lambda i: i not in heavy, GCALM, "^"), ("Frequent blinkers", lambda i: i in heavy, GHEAVY, "s")]
fig, ax = plt.subplots(figsize=(6.4, 2.35))
for gi, (glab, meth) in enumerate(G):
    for ri, (lab, sub, col, mk) in enumerate(grp):
        m, lo, hi, n = diff("50", meth, sub); x = gi * 4 + ri
        ax.vlines(x, lo, hi, color=col, lw=1.6); ax.plot(x, m, mk, color=col, ms=5.5, label=lab if gi == 0 else None)
        ax.text(x + 0.14, m, fr(m), va="center", fontsize=6.8, color="#222")
        ax.text(x, lo - 1.5, f"n={n}", ha="center", va="top", fontsize=6, color="#666")
        log.append(("fig2", glab.replace("\n", " "), lab, round(m, 1), round(lo, 1), round(hi, 1), n))
ax.axhline(0, color="#777", lw=0.9); ax.set_xticks([1, 5, 9]); ax.set_xticklabels([g[0] for g in G]); ax.grid(axis="x", visible=False)
ax.set_ylim(-31, 24); ax.set_ylabel("Sensitivity difference vs\nbest fixed threshold (points)")
ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=3)
fig.tight_layout(); fig.savefig(OUT + "fig1_groupes.pdf"); fig.savefig(OUT + "fig1_groupes.png", dpi=200); plt.close(fig)
# ---------- Figure 2 du rapport : (A) par type de parasite ; (B) seuils individuels
t = pd.read_csv(R + "par_type_par_participant.csv", dtype={"nettoyage": str})
t = t[(t.nettoyage == "50") & (t.type != "Quiet rest, eyes closed")]
keep = set(t[t.method == "A propre 60 s par électrode"].participant_id)   # 207 calibrables
t = t[t.participant_id.isin(keep)]
M = [(ev.M0_OPT, "Best fixed threshold", FIX, "o"), ("A 30 s par électrode", "Calibration, raw rest 30 s", RAW, "D"),
     ("A propre 60 s par électrode", "Calibration, blink-free rest 60 s", CLEAN, "s")]
tab = t[t.method.isin([m[0] for m in M])].groupby(["type", "method"]).sens_fenetre.mean().unstack() * 100
tab = tab.sort_values(ev.M0_OPT)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(tab))
for meth, lab, col, mk in M:
    a1.plot(tab[meth], y, mk, color=col, ms=4.6, label=lab, mfc=col if mk != "o" else "white", mew=1.2)
for i, (ty, r) in enumerate(tab.iterrows()):
    a1.hlines(i, r.min(), r.max(), color="#bbb", lw=0.8, zorder=0)
a1.set_yticks(y); a1.set_yticklabels([EN_TYPE.get(i, i) for i in tab.index]); a1.set_xlim(15, 100); a1.set_xlabel("Window sensitivity (%)")
a1.legend(loc="upper center", bbox_to_anchor=(0.3, -0.3), fontsize=6.6, frameon=False, ncol=1)
a1.set_title("A. By artifact type (207 participants)", fontsize=8, loc="left")
log.append(("fig3A", tab.round(1).to_dict()))
thr = pd.read_csv(R + "seuils_individuels.csv", index_col=0).iloc[:, 0]
thr2 = pd.read_csv(R + "seuils_individuels_nettoye.csv", index_col=0).iloc[:, 0]
bins = np.logspace(np.log10(30), np.log10(16000), 34)
a2.hist(thr, bins=bins, color="#c9c9c9", label=f"Raw rest ({len(thr)} participants)")
a2.hist(thr2, bins=bins, histtype="step", color=CLEAN, lw=1.6, label=f"Blink-free rest ({len(thr2)} participants)")
a2.axvline(100, color="#111", lw=1, ls="--"); a2.text(108, a2.get_ylim()[1] * 0.98, "100 µV", fontsize=6.8, va="top", ha="left", bbox=dict(fc="white", ec="none", pad=0.5))
a2.set_xscale("log"); a2.set_xticks([100, 300, 1000, 5000]); a2.set_xticklabels(["100", "300", "1000", "5000"])
a2.minorticks_off(); a2.set_xlabel("Threshold keeping 95% of rest (µV)"); a2.set_ylabel("Participants")
a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), fontsize=6.6, frameon=False)
a2.set_title("B. Individual threshold", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig2_types_seuils.pdf"); fig.savefig(OUT + "fig2_types_seuils.png", dpi=200); plt.close(fig)
log.append(("fig3B", dict(brut_med=thr.median(), brut_q=thr.quantile([.1, .9]).tolist(), sous100=(thr < 100).mean(),
                         net_med=thr2.median(), net_q=thr2.quantile([.1, .9]).tolist(), net_sous100=(thr2 < 100).mean())))
with open(OUT + "figures_valeurs.txt", "w") as f:
    for l in log: f.write(repr(l) + "\n")
print("\n".join(repr(l) for l in log))
