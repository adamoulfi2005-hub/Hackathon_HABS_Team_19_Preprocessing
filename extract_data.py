"""Extraction des données HABS (BDF + record_map + metadata.json).

Pour chaque participant / jour / tâche trouvé dans <data>/<source>/, le script écrit
dans <out>/<source>/<participant>/ :
  - <stem>_signals.npz   EEG, physio (ECG, Resp, GSR) et oculométrie, séparés,
                         avec le temps, les noms de canaux et la fréquence d'échantillonnage
  - <stem>_events.csv    événements du metadata.json recalés sur le temps du segment
                         (onset_seg_s = onset_s - metadata_time_origin_s)
et un index global <out>/index.csv (une ligne par enregistrement).

Usage
  python extract_data.py --data ./sample --out ./extracted
  python extract_data.py --data ./data --out ./extracted --source CURATED \
      --participants P001 P002 --tasks resting-state artefact
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PHYSIO = ["ECG", "Resp", "GSR"]


def import_loader(repo: Path):
    sys.path.insert(0, str(repo / "starting_notebooks"))
    from bdf_loader import load_bdf  # noqa: E402
    return load_bdf


def segment_events(meta: dict, task: str) -> pd.DataFrame:
    seg = meta["dataset_export"]["segments"][task]
    t0, dur = seg["metadata_time_origin_s"], seg["duration_s"]
    ev = pd.DataFrame(meta["events"])
    if ev.empty:
        return ev
    ev["onset_seg_s"] = ev["onset_s"] - t0
    ev["offset_seg_s"] = ev["onset_seg_s"] + ev["duration_s"].fillna(0)
    ev["inside"] = (ev["onset_seg_s"] >= 0) & (ev["onset_seg_s"] < dur)
    ev["complete"] = ev["inside"] & (ev["offset_seg_s"] <= dur)
    return ev[ev["inside"]].reset_index(drop=True)


def split_modalities(df: pd.DataFrame, channels: pd.DataFrame) -> dict:
    mod = dict(zip(channels["bdf_label"], channels["mne_type"]))
    eeg = [c for c in df.columns if mod.get(c) == "eeg"]
    physio = [c for c in PHYSIO if c in df.columns]
    gaze = [c for c in df.columns if c not in eeg + physio + ["time_s"]]
    out = {"time_s": df["time_s"].to_numpy()}
    for name, cols in (("eeg", eeg), ("physio", physio), ("gaze", gaze)):
        out[name] = df[cols].to_numpy(dtype=np.float32).T  # (n_channels, n_samples)
        out[f"{name}_ch"] = np.array(cols)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="racine du dataset (ou ./sample)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                   help="dossier du repo template (pour bdf_loader.py)")
    p.add_argument("--source", default="PREPROCESSED", choices=["PREPROCESSED", "CURATED"])
    p.add_argument("--participants", nargs="*")
    p.add_argument("--tasks", nargs="*", default=["resting-state", "artefact", "emotion-video"])
    a = p.parse_args()

    load_bdf = import_loader(a.repo)
    root = a.data / a.source
    rows = []
    for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
        if a.participants and pdir.name not in a.participants:
            continue
        for mfile in sorted(pdir.glob("*_metadata.json")):
            meta = json.loads(mfile.read_text())
            for task, seg in meta["dataset_export"]["segments"].items():
                bdf = pdir / seg["file"]
                if task not in a.tasks or not bdf.exists():
                    continue
                print(f"-> {bdf.name}")
                _, df, channels = load_bdf(bdf)
                sig = split_modalities(df, channels)
                sfreq = float(channels.loc[channels["mne_type"] == "eeg", "header_rate_hz"].iloc[0])
                odir = a.out / a.source / pdir.name
                odir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(odir / f"{bdf.stem}_signals.npz", sfreq=sfreq, **sig)
                ev = segment_events(meta, task)
                ev.to_csv(odir / f"{bdf.stem}_events.csv", index=False)
                rows.append({
                    "participant_id": pdir.name, "day": meta["dataset_export"]["day"],
                    "task": task, "file": bdf.name, "sfreq": sfreq,
                    "duration_s": round(len(sig["time_s"]) / sfreq, 3),
                    "n_eeg": len(sig["eeg_ch"]), "n_physio": len(sig["physio_ch"]),
                    "n_gaze": len(sig["gaze_ch"]), "n_events": len(ev),
                    "gaze_nan_pct": round(float(np.isnan(sig["gaze"]).mean() * 100), 1),
                })
                del df, sig
    a.out.mkdir(parents=True, exist_ok=True)
    idx = pd.DataFrame(rows)
    idx.to_csv(a.out / "index.csv", index=False)
    print(idx.to_string(index=False))


if __name__ == "__main__":
    main()
