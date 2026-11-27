"""Construit la base de travail à partir des blocs artefact et resting-state.

Chaque consigne du protocole (cligner des yeux, serrer la mâchoire, repos yeux fermés...)
est découpée en fenêtres de longueur fixe. On obtient une base EEG étiquetée qui sert de
vérité terrain pour la détection d'artefacts et l'évaluation de la qualité du signal.

Sorties dans --out
  windows_<source>.npz    X (n_fenetres, n_canaux, n_points) en µV, float32, à --sfreq Hz
                          + ch_names, sfreq
  windows_<source>.csv    une ligne par fenêtre (participant, jour, tâche, marker, label,
                          t_start_s dans le segment) dans le même ordre que X
  qc_channels_<source>.csv  stats par canal et par enregistrement (écart-type, amplitude
                          crête à crête, % de points plats, puissance 50 Hz relative)

Usage
  python build_dataset.py --data ./sample --out ./db
  python build_dataset.py --data ./data --out ./db --source CURATED --participants P001 P002
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import oaconvolve, resample_poly, welch

TASKS = ["artefact", "resting-state"]


def import_loader(repo: Path):
    sys.path.insert(0, str(repo / "starting_notebooks"))
    from bdf_loader import load_bdf  # noqa: E402
    return load_bdf


def marker_labels(repo: Path) -> dict[int, str]:
    m = pd.read_csv(repo / "starting_notebooks" / "markers.csv")
    return dict(zip(m["Start Marker"], m["Emotion or task"]))


def channel_qc(eeg: np.ndarray, sfreq: float) -> pd.DataFrame:
    f, pxx = welch(eeg, fs=sfreq, nperseg=int(2 * sfreq), axis=-1)
    line = pxx[:, (f >= 48) & (f <= 52)].sum(1) / pxx[:, (f >= 1) & (f <= 100)].sum(1)
    flat = (np.abs(np.diff(eeg, axis=1)) < 1e-6).mean(1)
    return pd.DataFrame({
        "std_uV": eeg.std(1), "ptp_uV": np.ptp(eeg, 1),
        "flat_pct": flat * 100, "line50_ratio": line,
    })


def eeglab_bandpass_kernel(srate: float, locutoff: float, hicutoff: float) -> np.ndarray:
    """Coefficients du passe-bande d'EEGLAB pop_eegfiltnew (plugin firfilt), réglages par défaut.

    Traduction de pop_eegfiltnew.m (ordre et bande de transition par défaut) et de firws.m
    (sinc fenêtrée, fenêtre de Hamming, gain unitaire en continu)."""
    fnyq = srate / 2
    edges = np.array([locutoff, hicutoff], dtype=float)
    max_tbw = np.array([edges[0], fnyq - edges[1]])   # bande de transition maximale possible
    max_df = max_tbw.min()
    df = min(max(edges[0] * 0.25, 2.0), max_df)        # heuristique d'EEGLAB (TRANSWIDTHRATIO = 0.25)
    order = int(np.ceil(3.3 / (df / srate) / 2) * 2)    # fenêtre de Hamming, ordre pair
    cutoffs = (edges + np.array([-df, df]) / 2) / srate # fréquences de coupure (-6 dB), en fraction de srate
    m = np.arange(-order / 2, order / 2 + 1)
    w = np.hamming(order + 1)

    def kernel(f):  # firws.m / fkernel : sinc fenêtrée, normalisée à 1 en continu
        b = np.empty_like(m)
        nz = m != 0
        b[~nz] = 2 * np.pi * f
        b[nz] = np.sin(2 * np.pi * f * m[nz]) / m[nz]
        b = b * w
        return b / b.sum()

    def spec_inv(b):  # firws.m / fspecinv : inversion spectrale
        b = -b
        b[len(b) // 2] += 1
        return b

    # passe-bas(f1) + passe-haut(f2) = coupe-bande, puis inversion = passe-bande (comme firws.m)
    return spec_inv(kernel(cutoffs[0]) + spec_inv(kernel(cutoffs[1])))


def eeglab_bandpass(x: np.ndarray, srate: float, locutoff: float, hicutoff: float) -> np.ndarray:
    """Filtre chaque ligne de x (canaux x temps) comme EEGLAB firfilt : phase linéaire, délai compensé,
    début et fin prolongés par la première et la dernière valeur. Convolution par oaconvolve (scipy)."""
    b = eeglab_bandpass_kernel(srate, locutoff, hicutoff)
    half = (len(b) - 1) // 2
    xpad = np.pad(x, ((0, 0), (half, half)), mode="edge")
    return oaconvolve(xpad, b[None, :], mode="valid", axes=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--source", default="PREPROCESSED", choices=["PREPROCESSED", "CURATED"])
    p.add_argument("--participants", nargs="*")
    p.add_argument("--win", type=float, default=2.0, help="longueur des fenêtres (s)")
    p.add_argument("--sfreq", type=int, default=250, help="fréquence de sortie (Hz)")
    p.add_argument("--step", type=float, default=None,
                   help="pas entre deux fenêtres (s). Par défaut = --win (pas de chevauchement). "
                        "Ex. --step 0.5 donne ~7 fenêtres par consigne de 5 s au lieu de 2")
    p.add_argument("--filter", action="store_true",
                   help="reproduit le prétraitement HABS SANS l'ICA (Dataset paper, section Preprocessing) : "
                        "T9/T10 exclues, passe-bande FIR 0,5-48 Hz identique à celui de HABS (EEGLAB "
                        "pop_eegfiltnew : design firws, fenêtre de Hamming, phase linéaire avec compensation "
                        "du délai, appliqué avec scipy.signal.oaconvolve), re-référencement à la moyenne (CAR). "
                        "Sorties suffixées _filtre")
    p.add_argument("--bad-auto", action="store_true",
                   help="(avec --filter) détecte les canaux défectueux sur le resting-state de chaque session "
                        "(écart-type robuste > 5x la médiane des canaux, ou < 0,1 µV = électrode morte) et les exclut de la "
                        "référence moyenne et des scores (NaN). Sorties suffixées _filtre_auto")
    a = p.parse_args()
    if a.bad_auto and not a.filter:
        p.error("--bad-auto s'utilise avec --filter")

    load_bdf, labels = import_loader(a.repo), marker_labels(a.repo)
    X, meta, qc, ch_ref = [], [], [], None
    rates_in = {}  # fréquence d'origine -> nb d'enregistrements (diagnostic)
    bad_by_session, bad_rows = {}, []  # canaux défectueux détectés (--bad-auto)
    # Avec --bad-auto, le resting-state (sans consigne d'artefact) est lu en premier pour détecter les canaux
    tasks = ["resting-state", "artefact"] if a.bad_auto else TASKS
    for pdir in sorted(d for d in (a.data / a.source).iterdir() if d.is_dir()):
        if a.participants and pdir.name not in a.participants:
            continue
        for mfile in sorted(pdir.glob("*_metadata.json")):
            m = json.loads(mfile.read_text())
            day = m["dataset_export"]["day"]
            for task in tasks:
                seg = m["dataset_export"]["segments"].get(task)
                if not seg or not (pdir / seg["file"]).exists():
                    continue
                print(f"-> {seg['file']}")
                _, df, chans = load_bdf(pdir / seg["file"])
                eeg_ch = chans.loc[chans["mne_type"] == "eeg", "bdf_label"].tolist()
                if a.filter:  # comme HABS : T9 et T10 exclues avant filtrage
                    eeg_ch = [c for c in eeg_ch if c not in ("T9", "T10")]
                if ch_ref is None:
                    ch_ref = eeg_ch
                common = [c for c in ch_ref if c in eeg_ch]
                if len(common) < len(ch_ref):
                    print(f"   canaux manquants : {sorted(set(ch_ref) - set(common))}")
                sf_in = float(chans.loc[chans["mne_type"] == "eeg", "header_rate_hz"].iloc[0])
                eeg = df[ch_ref].to_numpy(dtype=np.float64).T if not set(ch_ref) - set(eeg_ch) \
                    else df.reindex(columns=ch_ref).to_numpy(dtype=np.float64).T
                del df

                if a.filter:
                    # Comme HABS : passe-bande 0,5-48 Hz d'EEGLAB pop_eegfiltnew (firws, Hamming, phase
                    # linéaire avec compensation du délai, oaconvolve), puis référence moyenne (CAR).
                    # Ainsi, la seule différence avec PREPROCESSED est l'ICA.
                    eeg = np.array(eeg, dtype=np.float64, copy=True)  # pandas 3 renvoie un tableau en lecture seule
                    ok = ~np.isnan(eeg).any(axis=1)
                    eeg[ok] = eeglab_bandpass(eeg[ok], sf_in, 0.5, 48.0)
                    if a.bad_auto:
                        key = (pdir.name, day)
                        if key not in bad_by_session:  # 1er fichier de la session = resting-state si dispo
                            centred = eeg - np.nanmedian(eeg, axis=1, keepdims=True)
                            rstd = 1.4826 * np.nanmedian(np.abs(centred), axis=1)
                            ref = np.nanmedian(rstd[ok])
                            # Plate = électrode morte (< 0,1 µV). Pas de seuil relatif : Pz, POz, etc. sont naturellement faibles
                            # car proches des références en ligne (Cz/CPz), d'après Kevin (HABS)
                            bad = ok & ((rstd > 5 * ref) | (rstd < 0.1))
                            bad_by_session[key] = [ch_ref[i] for i in np.flatnonzero(bad)]
                            for i in np.flatnonzero(bad):
                                bad_rows.append({"participant_id": pdir.name, "day": day, "detected_on": task,
                                                 "channel": ch_ref[i], "robust_std_uV": float(rstd[i]),
                                                 "ratio_to_median": float(rstd[i] / ref)})
                        for c in bad_by_session[key]:
                            eeg[ch_ref.index(c)] = np.nan
                        ok = ~np.isnan(eeg).any(axis=1)
                    eeg[ok] = eeg[ok] - eeg[ok].mean(axis=0, keepdims=True)

                q = channel_qc(np.nan_to_num(eeg), sf_in)
                q.insert(0, "channel", ch_ref)
                q.insert(0, "task", task)
                q.insert(0, "day", day)
                q.insert(0, "participant_id", pdir.name)
                qc.append(q)

                # Rééchantillonnage EXACT vers --sfreq, quelle que soit la fréquence d'origine
                # (l'ancienne version divisait par un entier arrondi : 1024 Hz -> 256 Hz au lieu
                # de 250, donc des fenêtres de 512 points au lieu de 500 -> np.stack plantait)
                rates_in[sf_in] = rates_in.get(sf_in, 0) + 1
                if sf_in != a.sfreq:
                    ratio = Fraction(a.sfreq) / Fraction(sf_in).limit_denominator(10000)
                    eeg = resample_poly(eeg, ratio.numerator, ratio.denominator, axis=1)
                eeg = eeg.astype(np.float32)
                sf = float(a.sfreq)
                n = int(round(a.win * sf))
                t0 = seg["metadata_time_origin_s"]
                for ev in m["events"]:
                    on = ev["onset_s"] - t0
                    off = min(on + (ev["duration_s"] or 0), seg["duration_s"])
                    if on < 0 or on >= seg["duration_s"]:
                        continue
                    for s in np.arange(on, off - a.win + 1e-9, a.step or a.win):
                        i = int(round(s * sf))
                        if i + n <= eeg.shape[1]:
                            X.append(eeg[:, i:i + n])
                            meta.append({
                                "participant_id": pdir.name, "day": day, "task": task,
                                "marker_id": ev["marker_id"],
                                "label": labels.get(ev["marker_id"], ev["instruction_text"]),
                                "t_start_s": round(float(s), 3),
                            })

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"\nFréquences d'origine (Hz -> nb d'enregistrements) : {rates_in}")
    X = np.stack(X)
    n_nan = int(np.isnan(X).any(axis=2).any(axis=1).sum())
    if n_nan:
        print(f"{n_nan} fenêtres ont au moins un canal manquant (rempli de NaN)")
    tag = a.source + ("_filtre" if a.filter else "") + ("_auto" if a.bad_auto else "")
    if a.bad_auto:
        bad_df = pd.DataFrame(bad_rows, columns=["participant_id", "day", "detected_on", "channel",
                                                 "robust_std_uV", "ratio_to_median"])
        bad_df.to_csv(a.out / f"bad_channels_{tag}.csv", index=False)
        print(f"Canaux défectueux exclus : {len(bad_df)} au total, sur {len(bad_by_session)} sessions "
              f"({bad_df['channel'].value_counts().head(5).to_dict()})")
    np.savez_compressed(a.out / f"windows_{tag}.npz", X=X, ch_names=np.array(ch_ref), sfreq=sf)
    meta = pd.DataFrame(meta)
    meta.to_csv(a.out / f"windows_{tag}.csv", index=False)
    pd.concat(qc).to_csv(a.out / f"qc_channels_{tag}.csv", index=False)
    print(f"Fichiers écrits : windows_{tag}.npz / .csv")
    print(f"\nX {X.shape}  ({X.nbytes / 1e6:.0f} Mo)  sfreq {sf} Hz")
    print(meta.groupby(["task", "label"]).size().to_string())


if __name__ == "__main__":
    main()
