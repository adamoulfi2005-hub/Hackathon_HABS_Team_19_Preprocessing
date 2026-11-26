"""Point d'entrée imposé par HABS : rejoue tout le pipeline de l'équipe 19.

    process(data_dir, out_dir)

data_dir est la racine du dataset (./sample en local, /data sur le GPU, en lecture seule).
Tout ce qui est produit va dans out_dir :

  out_dir/
    results/features_<SOURCE>.csv        mesures de chaque fenêtre de 2 s
    results/ptp_channels_<SOURCE>.npz    crête-à-crête de chaque canal (calibration par canal)
    eval/<SOURCE>_<calib>/               sorties d'evaluate.py (summary.csv, figures...)
    run_summary.json                     ce qui a tourné, combien de participants, durées
    logs/                                sortie complète de chaque étape

Pipeline, pour chaque source (CURATED filtré comme HABS sans ICA, puis PREPROCESSED) :
  1. build_dataset.py  découpe les blocs artefact et resting-state en fenêtres de 2 s
  2. features.py       calcule les mesures de chaque fenêtre
  3. evaluate.py       compare seuil fixe et seuils calibrés (3 phases de calibration)

Les participants sont traités par lots : build_dataset.py garde toutes les fenêtres en
mémoire, ce qui ne tiendrait pas pour plusieurs centaines de participants. Chaque lot est
découpé puis mesuré, ses fenêtres brutes sont supprimées, et seules les mesures
(quelques Mo) sont gardées puis fusionnées.

Réglages dans process_config.json (à la racine du repo). Sans ce fichier, valeurs par défaut.

Test local : habs run --data ./sample --out ./out
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent

DEFAULTS = {
    # Sources traitées, dans l'ordre. CURATED est filtré (--filter) comme HABS, sans l'ICA.
    "sources": ["CURATED", "PREPROCESSED"],
    # null = tous les participants qui ont un bloc artefact ; sinon un nombre ou une liste d'IDs
    "participants": None,
    "batch_size": 20,          # participants découpés à la fois (mémoire)
    "win": 2.0,
    "step": 0.5,
    "score": "ptp_p90",
    "calibrations": ["repos_sans_cligner", "yeux_ouverts", "yeux_fermes"],
    "per_channel": True,       # ajoute la calibration par canal (--ptp-channels)
    "time_budget_min": 50,     # au-delà, on n'ouvre plus de nouveau lot (job GPU limité à 1 h)
}


# ------------------------------------------------------------------ utilitaires
def load_config() -> dict:
    cfg = dict(DEFAULTS)
    path = REPO / "process_config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return cfg


def run(cmd: list[str], log: Path) -> bool:
    """Lance une étape, écrit sa sortie dans log, renvoie True si elle a réussi."""
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        res = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        print(f"  ÉCHEC (code {res.returncode}), voir {log}", flush=True)
    return res.returncode == 0


def participants_with_artefact(src_dir: Path) -> list[str]:
    """Participants qui ont au moins un enregistrement du bloc artefact (les seuls évaluables)."""
    return sorted(p.name for p in src_dir.iterdir()
                  if p.is_dir() and any(p.glob("*_task-artefact_*.bdf")))


def select(parts: list[str], wanted) -> list[str]:
    if wanted is None:
        return parts
    if isinstance(wanted, int):
        return parts[:wanted]
    return [p for p in parts if p in set(wanted)]


def merge_batches(batch_dirs: list[Path], tag: str, results: Path) -> int:
    """Fusionne les mesures des lots. Les canaux peuvent différer d'un lot à l'autre
    (build_dataset.py prend les canaux du premier participant du lot) : on aligne sur l'union."""
    feats, mats, names = [], [], []
    for d in batch_dirs:
        csv, npz = d / f"features_{tag}.csv", d / f"ptp_channels_{tag}.npz"
        if not csv.exists():
            continue
        feats.append(pd.read_csv(csv))
        z = np.load(npz, allow_pickle=True)
        mats.append(z["P"])
        names.append([str(c) for c in z["ch_names"]])
    if not feats:
        return 0
    all_ch = list(dict.fromkeys(c for n in names for c in n))
    aligned = []
    for P, n in zip(mats, names):
        A = np.full((P.shape[0], len(all_ch)), np.nan, dtype=np.float32)
        A[:, [all_ch.index(c) for c in n]] = P
        aligned.append(A)
    df = pd.concat(feats, ignore_index=True)
    df.to_csv(results / f"features_{tag}.csv", index=False)
    np.savez_compressed(results / f"ptp_channels_{tag}.npz",
                        P=np.concatenate(aligned), ch_names=np.array(all_ch))
    return df["participant_id"].nunique()


# ------------------------------------------------------------------ pipeline
def process(data_dir: Path, out_dir: Path) -> None:
    t_start = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    cfg = load_config()
    py = sys.executable
    work, results, logs = out_dir / "work", out_dir / "results", out_dir / "logs"
    for d in (work, results, logs):
        d.mkdir(parents=True, exist_ok=True)
    summary = {"config": cfg, "sources": {}}
    print(f"Config : {json.dumps(cfg)}", flush=True)

    for source in cfg["sources"]:
        src_dir = data_dir / source
        if not src_dir.is_dir():
            print(f"\n[{source}] absent de {data_dir}, ignoré", flush=True)
            continue
        tag = source + ("_filtre" if source == "CURATED" else "")
        parts = select(participants_with_artefact(src_dir), cfg["participants"])
        print(f"\n[{tag}] {len(parts)} participant(s) avec un bloc artefact", flush=True)
        info = {"participants_selected": len(parts), "batches_done": 0}
        log = logs / f"{tag}.log"

        # 1-2. Découpage puis mesures, lot par lot
        batch_dirs = []
        bs = max(1, int(cfg["batch_size"]))
        for b in range(0, len(parts), bs):
            elapsed = (time.time() - t_start) / 60
            if elapsed > cfg["time_budget_min"]:
                print(f"  budget de {cfg['time_budget_min']} min atteint ({elapsed:.0f} min) : "
                      f"arrêt après {info['batches_done']} lot(s)", flush=True)
                info["stopped_on_time_budget"] = True
                break
            batch = parts[b:b + bs]
            bdir = work / f"{tag}_lot{b // bs:03d}"
            bdir.mkdir(parents=True, exist_ok=True)
            print(f"  lot {b // bs + 1} : {batch[0]} à {batch[-1]} ({elapsed:.1f} min écoulées)", flush=True)
            cmd = [py, "build_dataset.py", "--data", data_dir, "--out", bdir, "--source", source,
                   "--win", cfg["win"], "--step", cfg["step"], "--participants", *batch]
            if source == "CURATED":
                cmd.append("--filter")
            if not run(cmd, log):
                continue
            if not run([py, "features.py", "--db", bdir, "--out", bdir], log):
                continue
            for f in bdir.glob("windows_*.npz"):  # fenêtres brutes : lourdes et inutiles après les mesures
                f.unlink()
            batch_dirs.append(bdir)
            info["batches_done"] += 1

        n = merge_batches(batch_dirs, tag, results)
        info["participants_in_features"] = n
        if n == 0:
            summary["sources"][tag] = info
            continue

        # 3. Évaluation, une fois par phase de calibration
        info["evaluations"] = {}
        for calib in cfg["calibrations"]:
            edir = out_dir / "eval" / f"{tag}_{calib}"
            cmd = [py, "evaluate.py", "--features", results / f"features_{tag}.csv", "--out", edir,
                   "--score", cfg["score"], "--calib", calib, "--win", cfg["win"]]
            if cfg["per_channel"]:
                cmd += ["--ptp-channels", results / f"ptp_channels_{tag}.npz"]
            info["evaluations"][calib] = "ok" if run(cmd, logs / f"eval_{tag}_{calib}.log") else "échec"
        summary["sources"][tag] = info

    shutil.rmtree(work, ignore_errors=True)
    summary["minutes"] = round((time.time() - t_start) / 60, 1)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nTerminé en {summary['minutes']} min. Résumé : {out_dir / 'run_summary.json'}", flush=True)


if __name__ == "__main__":  # python process.py <data_dir> <out_dir>, équivalent à habs run
    process(Path(sys.argv[1]), Path(sys.argv[2]))
