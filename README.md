# Predicting Self-Reported Stress Levels During Cognitive Tasks From Physiological Signals and Facial Movements

Code of my Master's thesis (Data Science & Society, Tilburg University). The thesis uses data from the NERVE project.
Participants did a baseline and three cognitive tasks (Stroop, mental arithmetic and face recall) and rated their stress
after every task. The scripts predict that rating from GSR, PPG and video, with regression (0-9) and classification (low, medium, high).

## Data

The data is not part of this repository. The scripts expect this folder structure:

```
data/raw/psychopy/                       PsychoPy logs (task times and stress ratings)
data/raw/obs_logs/                       OBS logs (start of the video recording)
data/raw/ppg/                            Shimmer exports (GSR and PPG)
data/raw/video/                          session videos (pXX.mp4)
data/raw/qualtrics/NERVE_background.csv  PSS-10, age and gender
```

Everything the scripts make goes to `data/processed/` and `results/`.

## Installation

Python 3.12.2 was used. The packages that are needed are imported at the top of every script.

OpenFace 2.2.0 has to be installed separately (https://github.com/TadasBaltrusaitis/OpenFace). Set `OPENFACE_EXE`
at the top of `06_openface.py` to the place of `FeatureExtraction.exe`.

## Scripts

All scripts are run from the main folder of the repository (next to the `data/` folder), in this order.

| Script | What it does |
|---|---|
| `01_sync.py` | Finds the baseline and task windows and links them to the GSR, PPG and video times |
| `02_gsr_preprocessing.py` | Cleans the skin conductance and finds the SCRs |
| `02b_gsr_check.py` | Figures for the visual check of every GSR window, and reads the filled-in sheet back in |
| `03_gsr_features.py` | SCL and SCR features per window |
| `04_ppg_preprocessing.py` | Cleans the PPG, detects the peaks and writes the RR intervals |
| `04b_ppg_check.py` | Figures for the visual check of every PPG window, and reads the filled-in sheet back in |
| `05_ppg_features.py` | HRV features per window |
| `06_openface.py` | Runs OpenFace on the four windows of every participant |
| `06b_video_check.py` | AU check sheets for 10 participants and the summary of the check |
| `07_video_features.py` | AU, blink and head features per window |
| `08_features_eda.py` | Merges all features, baseline correction, final sample and the EDA numbers |
| `09_modelling.py` | Hold-out split, nested cross-validation, hold-out test, error analysis and permutation importance |
| `10_figures.py` | Figures of the thesis |

### Running the pipeline

```
python 01_sync.py
python 02_gsr_preprocessing.py
python 02b_gsr_check.py figures
```

Fill in `data/processed/gsr/review/review_sheet_GSR.xlsx`, then:

```
python 02b_gsr_check.py apply
python 02_gsr_preprocessing.py
python 03_gsr_features.py
python 04_ppg_preprocessing.py
python 04b_ppg_check.py figures
```

Fill in `data/processed/ppg/review/review_sheet_PPG.xlsx`, then:

```
python 04b_ppg_check.py apply
python 05_ppg_features.py
python 06_openface.py pXX
python 06b_video_check.py figures pXX
python 06b_video_check.py summary
python 07_video_features.py
python 08_features_eda.py
```

`06_openface.py` takes the participants as arguments. `06b_video_check.py figures` is run for each of the 10 checked
participants, after that the outcomes are filled in `data/processed/video/au_check.csv`.

The modelling is done per task (`regression` or `classification`):

```
python 09_modelling.py prepare
python 09_modelling.py cv regression
python 09_modelling.py evaluate regression
python 09_modelling.py holdout regression
python 09_modelling.py results
python 09_modelling.py importance regression
```

`prepare` makes the hold-out split and does not overwrite an existing split. The cross-validation took about 16 hours
per task on my laptop. When it stops halfway it can be started again and skips the repeats that are already done. The hold-out set is only used once, so
`holdout` does not run again when its predictions already exist. `results` needs both tasks, so run `cv`, `evaluate` and `holdout` for both tasks first, then
`results`, then `importance` for both tasks.

```
python 10_figures.py
```

## Reproducibility

Seed 1 is used for every random step. The outer folds of repeat r use seed 1 + r (so 2 to 11).

## Use of AI

Claude Code was used for help with writing the code, debugging and making the figures, based on my own designs in
PowerPoint and Canva (see DSECT in the thesis).

## Author

Stijn Slots
