# Calibrer un seuil d'amplitude EEG sur chaque personne

**Équipe 19 · Neuro-AI Hackathon HABS 2026 (Université Paris-Saclay)** · Evan Yeh, Adam Oulfi · Mentor : Kévin Avrilla
Thème : prétraitement des biosignaux · 📄 **[Rapport (PDF)](docs/rapport/Rapport_equipe19_HABS_FR.pdf)**

## La question

Rejeter les fenêtres d'EEG dont l'amplitude crête-à-crête dépasse une valeur fixe (souvent 100 µV) est la méthode
de nettoyage la plus simple. Mais l'amplitude de base varie d'une personne et d'une électrode à l'autre.

> Dans quelle mesure une calibration individuelle de courte durée améliore-t-elle la détection des artefacts EEG
> par seuillage crête-à-crête, par rapport à un seuil fixe conventionnel ?

Données : le bloc « artefact » de **222 participants** HABS (60 s de repos, 7 parasites produits sur consigne,
60 s de repos). Les seuils sont réglés à 95 % de spécificité sur les *autres* participants ; les fausses alarmes
sont mesurées sur le 2e repos, que la calibration n'a pas vu, débarrassé de ses clignements.

## Ce que nous avons trouvé

| | Écart de sensibilité avec le meilleur seuil fixe |
|---|---|
| **Comparaison principale (fixée à l'avance)** : seuil par électrode calibré sur 30 s de repos brut | **−5,8 points** [−10,4 ; −1,3] |
| Dont participants qui clignent beaucoup (analyse après coup) | −18,3 points [−25,8 ; −10,8] |
| **Calibration sur un repos sans clignement, 60 s (exploratoire)** | **+13,1 points** [+8,7 ; +17,6], à fausses alarmes égales |
| Calibration faite un autre jour | −16 à −18 points |

**En une phrase :** une calibration individuelle n'aide que si le repos de calibration ne contient que ce que l'on
considère comme normal. Sur un repos brut, la calibration apprend les clignements comme « normaux » et laisse passer
les parasites.

![Figure 1 : écart par groupe de participants](docs/figures/fig1_groupes.png)
![Figure 3 : écart selon la durée de calibration et la façon de juger](docs/figures/fig3_duree.png)
![Figure 2 : sensibilité par type de parasite et seuil individuel](docs/figures/fig2_types_seuils.png)

## Reproduire les résultats

```bash
pip install -r requirements.txt

# 1. Données brutes (CURATED) : blocs artefact et resting-state, environ 23 Go.
#    Une commande par motif (hf download ne prend en compte qu'un seul --include).
REPO=HABSteam/multimodal-eeg-emotion
hf download $REPO --repo-type dataset --local-dir ./data --include "*.csv"
hf download $REPO --repo-type dataset --local-dir ./data --include "CURATED/*/*artefact*"
hf download $REPO --repo-type dataset --local-dir ./data --include "CURATED/*/*resting-state*"
hf download $REPO --repo-type dataset --local-dir ./data --include "CURATED/*/*metadata.json"

# 2. Prétraitement, scores, détection des clignements et protocole fixé à l'avance (environ 1 h 10)
nohup bash run_final.sh > calcul_final.log 2>&1 &
#    -> results/v21_final_sortie.txt : comparaison principale (−5,8 points)

# 3. Analyse exploratoire (calibration sans clignement) et chiffres du rapport (environ 10 min chacun)
python explo_calib_propre.py --features final/results/features_CURATED_filtre_auto.csv \
  --ptp-channels final/results/ptp_channels_CURATED_filtre_auto.npz \
  --blinks final/db/blinks_fp.csv --out results/explo_calib_propre
python analyse_rapport.py              # toutes les méthodes, par type, seuils individuels -> results/rapport/
python analyse_rapport.py --corrige    # contrôle de robustesse (étiquetage) -> results/rapport_corrige/
python stats_rapport.py                # tous les chiffres du rapport -> results/rapport/chiffres_rapport.txt
python figures_rapport.py              # figures 1 à 3 du rapport -> results/figures_rapport/
```

Aucune donnée de regard (eye-tracking) n'est utilisée, conformément à la consigne de HABS.

## Les scripts

| Script | Rôle |
|---|---|
| `build_dataset.py` | Filtre 0,5–48 Hz identique à celui de HABS (traduction de `pop_eegfiltnew` d'EEGLAB), exclusion des électrodes défectueuses, référence moyenne, fenêtres de 2 s (pas de 0,5 s) |
| `features.py` | Amplitude crête-à-crête par électrode et score de chaque fenêtre (90e percentile sur les électrodes) |
| `blinks_fp.py` | Détecteur de clignements sur Fp1/Fp2, figé avant le calcul |
| `evaluate_v21.py` | Protocole d'évaluation fixé le 27/11 : seuils fixes et calibrés, validation *leave-one-participant-out*, IC bootstrap |
| `explo_calib_propre.py` | Analyse exploratoire : calibration sur les seules fenêtres de repos sans clignement |
| `analyse_rapport.py`, `stats_rapport.py`, `figures_rapport.py` | Tous les chiffres et figures du rapport |
| `make_lots.py`, `merge_lots.py`, `run_final.sh` | Calcul par lots sur les 222 participants |

Fichiers des premières étapes, non utilisés par le rapport : `evaluate.py` et `analysis.py` (premier protocole,
abandonné), `extract_data.py`, `download_data.sh`, `process.py` (modèle du hackathon).

Modèle de dépôt d'origine : [HABS-BRAIN/habs-hackathon-template](https://github.com/HABS-BRAIN/habs-hackathon-template)
(description des données : [DATASET.md](DATASET.md)).
