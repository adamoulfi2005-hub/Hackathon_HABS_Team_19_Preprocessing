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
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)  # moyennes de canaux NaN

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
    # Les canaux absents d'un enregistrement valent NaN : toutes les agrégations ignorent les NaN
    ptp = np.nanmax(X, axis=2) - np.nanmin(X, axis=2)  # amplitude crête-à-crête par canal (µV)
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, X.shape[2]), axis=-1)
    frontal_idx = [i for i, c in enumerate(ch_names) if c in FRONTAL] or list(range(len(ch_names)))
    return ptp.astype(np.float32), pd.DataFrame({
        # Score utilisé par le rejet standard : le pire canal de la fenêtre
        "ptp_max": np.nanmax(ptp, axis=1),
        "ptp_p90": np.nanpercentile(ptp, 90, axis=1),
        "ptp_median": np.nanmedian(ptp, axis=1),
        # Basses fréquences sur l'avant du crâne -> yeux
        "log_lowfreq_frontal": np.log10(np.nanmean(band_power(freqs, psd[:, frontal_idx, :], 0.5, 4), axis=1) + 1e-12),
        # Hautes fréquences sur tous les canaux -> muscles (mâchoire, déglutition)
        # 30-45 Hz : la version PREPROCESSED est filtrée à 48 Hz, on garde la même bande partout
        "log_highfreq": np.log10(np.nanmean(band_power(freqs, psd, 30, 45), axis=1) + 1e-12),
        # Pics isolés
        "kurtosis_max": np.nanmax(kurtosis(X, axis=2), axis=1),
        "worst_channel": [ch_names[i] for i in np.nanargmax(ptp, axis=1)],
        "n_missing_channels": np.isnan(ptp).sum(axis=1),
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
    ptp = np.concatenate([p[0] for p in parts])
    feats = pd.concat([p[1] for p in parts], ignore_index=True)
    return pd.concat([meta.reset_index(drop=True), feats], axis=1), ptp, ch_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="./db")
    ap.add_argument("--out", default="./results")
    ap.add_argument("--source", default=None,
                    help="ne traiter que db/windows_<SOURCE>.npz (ex. CURATED_filtre_auto) ; par défaut tout")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pattern = f"windows_{args.source}.npz" if args.source else "windows_*.npz"
    npz_files = sorted(glob.glob(os.path.join(args.db, pattern)))
    if not npz_files:
        raise SystemExit(f"Aucun windows_*.npz dans {args.db} : lancer build_dataset.py d'abord")
    for npz_path in npz_files:
        source = os.path.basename(npz_path)[len("windows_"):-len(".npz")]
        csv_path = os.path.join(args.db, f"windows_{source}.csv")
        df, ptp, ch_names = process_source(npz_path, csv_path)
        out = os.path.join(args.out, f"features_{source}.csv")
        df.to_csv(out, index=False)
        # Amplitude crête-à-crête de chaque canal, pour la calibration par canal (evaluate.py --ptp-channels)
        np.savez_compressed(os.path.join(args.out, f"ptp_channels_{source}.npz"), P=ptp, ch_names=np.array(ch_names))
        n_part = df["participant_id"].nunique()
        print(f"{source}: {len(df)} fenêtres, {n_part} participant(s) -> {out}")


if __name__ == "__main__":
    main()
