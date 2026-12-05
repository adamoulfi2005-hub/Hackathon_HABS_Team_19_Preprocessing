# Calibrating an EEG amplitude threshold to each person

**Team 19 · HABS Neuro-AI Hackathon 2026 (Université Paris-Saclay)** · Evan Yeh, Adam Oulfi · Mentor: Kévin Avrilla
Theme: biosignal preprocessing · 📄 **[Report (PDF)](docs/rapport/Report_team19_HABS_EN.pdf)**

## The question

Rejecting EEG windows whose peak-to-peak amplitude exceeds a fixed value (often 100 µV) is the simplest cleaning
method. But baseline amplitude varies across people and electrodes.

> To what extent does a short individual calibration improve EEG artifact detection by peak-to-peak thresholding,
> compared with a conventional fixed threshold?

Data: the artifact block of **222 HABS participants** (60 s of rest, 7 artifacts produced on instruction, 60 s of
rest). Thresholds are set at 95% specificity on the *other* participants; false alarms are measured on the second
rest, unseen by the calibration and cleaned of its blinks.

## What we found

| | Sensitivity difference vs the best fixed threshold |
|---|---|
| **Main comparison (pre-specified)**: per-electrode threshold calibrated on 30 s of raw rest | **−5.8 points** [−10.4, −1.3] |
| Frequent blinkers only (post hoc) | −18.3 points [−25.8, −10.8] |
| **Calibration on blink-free rest, 60 s (exploratory)** | **+13.1 points** [+8.7, +17.6], at equal false-alarm rates |
| Calibration recorded on another day | −16 to −18 points |

**In one sentence:** an individual calibration helps only if the calibration rest contains nothing but what is
considered normal. On raw rest, the calibration learns blinks as "normal" and lets artifacts through.

![Figure 1: sensitivity difference by participant group](docs/figures/fig1_groupes.png)
![Figure 3: sensitivity difference by calibration duration and evaluation rule](docs/figures/fig3_duree.png)
![Figure 2: sensitivity by artifact type and individual threshold](docs/figures/fig2_types_seuils.png)

## Reproducing the results

```bash
pip install -r requirements.txt

# 1. Raw data (CURATED): artifact and resting-state blocks, about 23 GB.
#    One command per pattern (hf download only takes one --include into account).
REPO=HABSteam/multimodal-eeg-emotion
hf download $REPO --repo-type dataset --local-dir ./data --include "*.csv"
hf download $REPO --repo-type dataset --local-dir ./data --include "CURATED/*/*artefact*"
hf download $REPO --repo-type dataset --local-dir ./data --include "CURATED/*/*resting-state*"
hf download $REPO --repo-type dataset --local-dir ./data --include "CURATED/*/*metadata.json"

# 2. Preprocessing, scores, blink detection and the pre-specified protocol (about 1 h 10 min)
nohup bash run_final.sh > calcul_final.log 2>&1 &
#    -> results/v21_final_sortie.txt: main comparison (−5.8 points)

# 3. Exploratory analysis (blink-free calibration) and all report numbers (about 10 min each)
python explo_calib_propre.py --features final/results/features_CURATED_filtre_auto.csv \
  --ptp-channels final/results/ptp_channels_CURATED_filtre_auto.npz \
  --blinks final/db/blinks_fp.csv --out results/explo_calib_propre
python analyse_rapport.py              # all methods, by artifact type, individual thresholds -> results/rapport/
python analyse_rapport.py --corrige    # robustness check (labelling) -> results/rapport_corrige/
python stats_rapport.py                # every number in the report -> results/rapport/chiffres_rapport.txt
python figures_rapport.py              # report figures 1 to 3 -> results/figures_rapport/
```

No gaze (eye-tracking) data is used, following HABS instructions. Script comments and output files are in French.

## Scripts

| Script | Role |
|---|---|
| `build_dataset.py` | 0.5–48 Hz filter identical to the HABS one (translation of EEGLAB's `pop_eegfiltnew`), faulty-electrode exclusion, average reference, 2-s windows (0.5-s step) |
| `features.py` | Peak-to-peak amplitude per electrode and window score (90th percentile across electrodes) |
| `blinks_fp.py` | Blink detector on Fp1/Fp2, frozen before the computation |
| `evaluate_v21.py` | Evaluation protocol fixed on 27 November: fixed and calibrated thresholds, leave-one-participant-out validation, bootstrap CIs |
| `explo_calib_propre.py` | Exploratory analysis: calibration on blink-free rest windows only |
| `analyse_rapport.py`, `stats_rapport.py`, `figures_rapport.py` | All numbers and figures of the report |
| `make_lots.py`, `merge_lots.py`, `run_final.sh` | Batch computation over the 222 participants |

Files from earlier stages, not used by the report, are in [`archive/`](archive): `evaluate.py` and `analysis.py`
(first protocol, abandoned), `extract_data.py` and `download_data.sh`. `process.py` stays at the root because the
hackathon template's GPU workflow calls it.

Original template: [HABS-BRAIN/habs-hackathon-template](https://github.com/HABS-BRAIN/habs-hackathon-template)
(data description: [DATASET.md](DATASET.md)).
