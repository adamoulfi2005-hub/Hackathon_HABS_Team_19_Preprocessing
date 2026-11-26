"""Calcule quelques caractéristiques simples pour chaque fenêtre EEG de 2 s.

Entrée  : db/windows_<SOURCE>.npz (X en µV, ch_names, sfreq) + db/windows_<SOURCE>.csv
Sortie  : results/features_<SOURCE>.csv (une ligne par fenêtre, mêmes lignes que le CSV d'entrée)

Usage   : python features.py --db ./db --out ./results
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis

# Électrodes frontales : les plus touchées par les clignements et mouvements des yeux
FRONTAL = ["Fp1", "Fp2", "Fpz", "AF7", "AF8", "AF3", "AF4"]
CHUNK = 2000  # nb de fenêtres traitées à la fois (limite la mémoire)


def band_power(freqs, psd, lo, hi):
    """Puissance moyenne entre lo et hi Hz (dernier axe = fréquences)."""
    mask = (freqs >= lo) & (freqs < hi)
    return psd[..., mask].mean(axis=-1)


def features_for_chunk(X, ch_names, sfreq):
    """X : (n_fenêtres, n_canaux, n_points) en µV -> DataFrame de caractéristiques."""
    X = X.astype(np.float64)
    ptp = X.max(axis=2) - X.min(axis=2)  # amplitude crête-à-crête par canal (µV)
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, X.shape[2]), axis=-1)
    frontal_idx = [i for i, c in enumerate(ch_names) if c in FRONTAL] or list(range(len(ch_names)))
    return pd.DataFrame({
        # Score utilisé par le rejet standard : le pire canal de la fenêtre
        "ptp_max": ptp.max(axis=1),
        "ptp_p90": np.percentile(ptp, 90, axis=1),
        "ptp_median": np.median(ptp, axis=1),
        # Basses fréquences sur l'avant du crâne -> yeux
        "log_lowfreq_frontal": np.log10(band_power(freqs, psd[:, frontal_idx, :], 0.5, 4).mean(axis=1) + 1e-12),
        # Hautes fréquences sur tous les canaux -> muscles (mâchoire, déglutition)
        "log_highfreq": np.log10(band_power(freqs, psd, 30, 80).mean(axis=1) + 1e-12),
        # Pics isolés
        "kurtosis_max": kurtosis(X, axis=2).max(axis=1),
        "worst_channel": [ch_names[i] for i in ptp.argmax(axis=1)],
    })


def process_source(npz_path, csv_path):
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]
    ch_names = [str(c) for c in data["ch_names"]]
    sfreq = float(data["sfreq"])
    meta = pd.read_csv(csv_path)
    if len(meta) != X.shape[0]:
        raise ValueError(f"{csv_path}: {len(meta)} lignes mais {X.shape[0]} fenêtres dans {npz_path}")
    parts = [features_for_chunk(X[i:i + CHUNK], ch_names, sfreq) for i in range(0, X.shape[0], CHUNK)]
    feats = pd.concat(parts, ignore_index=True)
    return pd.concat([meta.reset_index(drop=True), feats], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="./db")
    ap.add_argument("--out", default="./results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    npz_files = sorted(glob.glob(os.path.join(args.db, "windows_*.npz")))
    if not npz_files:
        raise SystemExit(f"Aucun windows_*.npz dans {args.db} : lancer build_dataset.py d'abord")
    for npz_path in npz_files:
        source = os.path.basename(npz_path)[len("windows_"):-len(".npz")]
        csv_path = os.path.join(args.db, f"windows_{source}.csv")
        df = process_source(npz_path, csv_path)
        out = os.path.join(args.out, f"features_{source}.csv")
        df.to_csv(out, index=False)
        n_part = df["participant_id"].nunique()
        print(f"{source}: {len(df)} fenêtres, {n_part} participant(s) -> {out}")


if __name__ == "__main__":
    main()
