"""
01 synchronisation
Finds the baseline and the three task windows in the PsychoPy log of every participant. The start and end of every
window are written as clock time (unix seconds) for the GSR and PPG, and as seconds for the start of the video
recording (OBS log) for the video.
"""

import glob
import os
import sys
from datetime import datetime

import pandas as pd

PSYCHOPY_DIR = "data/raw/psychopy"
OBS_DIR = "data/raw/obs_logs"
OUT_DIR = "data/processed/synced"

# task, from beginning to end of the tasks
TASKS = {"stroop": ("trials_stroop", "blank.stopped"),
         "arithmetic": ("trials_arithmetic", "arithmetic_2.stopped"),
         "face_recall": ("trials_faceRecall", "face_recall_blank_2.stopped")}
BASELINE = "breathe_normally"


def task_window(log, loop, end_col):
    trials = log[log[f"{loop}.thisN"].notna()]
    first, last = trials.iloc[0], trials.iloc[-1]
    # start = the first thing on screen in the first trial
    started = [float(first[c]) for c in log.columns if c.endswith(".started") and pd.notna(first[c])]
    return min(started), float(last[end_col])


def baseline_window(log):
    row = log[log[f"{BASELINE}.started"].notna() & log[f"{BASELINE}.stopped"].notna()].iloc[0]
    return float(row[f"{BASELINE}.started"]), float(row[f"{BASELINE}.stopped"])


def obs_start(participant):
    with open(os.path.join(OBS_DIR, participant), encoding="utf-8") as f:
        for line in f:
            if line.startswith("EVENT:START RECORDING"):
                return datetime.strptime(line.split("@", 1)[1].strip()[:19], "%Y-%m-%d %H:%M:%S")


def sync(participant):
    path = sorted(glob.glob(os.path.join(PSYCHOPY_DIR, f"{participant}_*.csv")))[0]
    log = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    # Setting the correct time
    exp_start = datetime.strptime(log["expStart"].iloc[0].strip(), "%Y-%m-%d %Hh%M.%S.%f %z")
    video_start = obs_start(participant).replace(tzinfo=exp_start.tzinfo)

    windows = {task: task_window(log, loop, end_col) for task, (loop, end_col) in TASKS.items()}
    windows["baseline"] = baseline_window(log)

    rows = []
    for task, (start, end) in windows.items():
        start_abs = exp_start.timestamp() + start
        end_abs = exp_start.timestamp() + end
        rows.append({"participant": participant, "task": task,
                     "start_s": start, "end_s": end, "duration_s": end - start,
                     "start_abs_unix": start_abs, "end_abs_unix": end_abs,
                     "start_video_s": (datetime.fromtimestamp(start_abs, exp_start.tzinfo) - video_start).total_seconds(),
                     "end_video_s": (datetime.fromtimestamp(end_abs, exp_start.tzinfo) - video_start).total_seconds()})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"{participant}_task_windows.csv"), index=False)
    print(participant)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    participants = sys.argv[1:]
    if not participants:
        files = glob.glob(os.path.join(PSYCHOPY_DIR, "p*_*.csv"))
        participants = sorted({os.path.basename(f).split("_")[0] for f in files}, key=lambda p: int(p[1:]))
    for participant in participants:
        sync(participant)


if __name__ == "__main__":
    main()
