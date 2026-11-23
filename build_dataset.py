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
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import decimate, welch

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
    a = p.parse_args()

    load_bdf, labels = import_loader(a.repo), marker_labels(a.repo)
    X, meta, qc, ch_ref = [], [], [], None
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
                if ch_ref is None:
                    ch_ref = eeg_ch
                common = [c for c in ch_ref if c in eeg_ch]
                if len(common) < len(ch_ref):
                    print(f"   canaux manquants : {sorted(set(ch_ref) - set(common))}")
                sf_in = float(chans.loc[chans["mne_type"] == "eeg", "header_rate_hz"].iloc[0])
                eeg = df[ch_ref].to_numpy(dtype=np.float64).T if not set(ch_ref) - set(eeg_ch) \
                    else df.reindex(columns=ch_ref).to_numpy(dtype=np.float64).T
                del df

                q = channel_qc(np.nan_to_num(eeg), sf_in)
                q.insert(0, "channel", ch_ref)
                q.insert(0, "task", task)
                q.insert(0, "day", day)
                q.insert(0, "participant_id", pdir.name)
                qc.append(q)

                factor = int(round(sf_in / a.sfreq))
                eeg = decimate(eeg, factor, axis=1, zero_phase=True).astype(np.float32)
                sf = sf_in / factor
                n = int(a.win * sf)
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
    X = np.stack(X)
    np.savez_compressed(a.out / f"windows_{a.source}.npz", X=X, ch_names=np.array(ch_ref), sfreq=sf)
    meta = pd.DataFrame(meta)
    meta.to_csv(a.out / f"windows_{a.source}.csv", index=False)
    pd.concat(qc).to_csv(a.out / f"qc_channels_{a.source}.csv", index=False)
    print(f"\nX {X.shape}  ({X.nbytes / 1e6:.0f} Mo)  sfreq {sf} Hz")
    print(meta.groupby(["task", "label"]).size().to_string())


if __name__ == "__main__":
    main()
