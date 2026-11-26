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
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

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
                        "T9/T10 exclues, passe-bande 0,5-48 Hz à phase nulle, re-référencement à la moyenne (CAR). "
                        "Sorties suffixées _filtre")
    a = p.parse_args()

    load_bdf, labels = import_loader(a.repo), marker_labels(a.repo)
    X, meta, qc, ch_ref = [], [], [], None
    rates_in = {}  # fréquence d'origine -> nb d'enregistrements (diagnostic)
    for pdir in sorted(d for d in (a.data / a.source).iterdir() if d.is_dir()):
        if a.participants and pdir.name not in a.participants:
            continue
        for mfile in sorted(pdir.glob("*_metadata.json")):
            m = json.loads(mfile.read_text())
            day = m["dataset_export"]["day"]
            for task in TASKS:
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
                    # Comme HABS : passe-bande 0,5-48 Hz à phase nulle (HABS : FIR style EEGLAB ;
                    # ici Butterworth d'ordre 4 aller-retour, approximation), puis référence moyenne (CAR)
                    sos = butter(4, [0.5, 48.0], btype="bandpass", fs=sf_in, output="sos")
                    eeg = np.array(eeg, dtype=np.float64, copy=True)
                    ok = ~np.isnan(eeg).any(axis=1)
                    eeg[ok] = sosfiltfilt(sos, eeg[ok], axis=1)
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
    tag = a.source + ("_filtre" if a.filter else "")
    np.savez_compressed(a.out / f"windows_{tag}.npz", X=X, ch_names=np.array(ch_ref), sfreq=sf)
    meta = pd.DataFrame(meta)
    meta.to_csv(a.out / f"windows_{tag}.csv", index=False)
    pd.concat(qc).to_csv(a.out / f"qc_channels_{tag}.csv", index=False)
    print(f"Fichiers écrits : windows_{tag}.npz / .csv")
    print(f"\nX {X.shape}  ({X.nbytes / 1e6:.0f} Mo)  sfreq {sf} Hz")
    print(meta.groupby(["task", "label"]).size().to_string())


if __name__ == "__main__":
    main()
