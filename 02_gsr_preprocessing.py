"""
GSR preprocessing
Cleans the skin conductance of every window and finds the SCRs.
"""

import glob
import os
import warnings
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

RAW_DIR = "data/raw/ppg"
WINDOWS_DIR = "data/processed/synced"
OUT_DIR = "data/processed/gsr"

TASKS = ["stroop", "arithmetic", "face_recall", "baseline"]
TRIM_START_S = 30.0      # first 30 s of every window are trimmed (see Methods)
PROC_FS = 16             # frequency (Hz) after cleaning
GAP_SAMPLES = 2          # more missing samples than this = gap

SKIPROWS = [0, 2]
TIME_COL = "Timestamp_Unix_CAL"
SC_COL = "GSR_Skin_Conductance_CAL"
RANGE_COL = "GSR_Range_CAL"


def list_participants():
    ids = [f.split("_")[0] for f in os.listdir(WINDOWS_DIR) if f.endswith("_task_windows.csv")]
    return sorted(ids, key=lambda p: int(p[1:]))


def find_shimmer_file(participant):
    matches = glob.glob(os.path.join(RAW_DIR, f"{participant.upper()}_Shimmer*.csv"))
    return matches[0] if matches else None


def load_windows(participant):
    path = os.path.join(WINDOWS_DIR, f"{participant}_task_windows.csv")
    return pd.read_csv(path, usecols=["task", "start_abs_unix", "end_abs_unix"])


def load_shimmer(path):
    header = pd.read_csv(path, sep="\t", skiprows=SKIPROWS, nrows=0).columns
    names = {}
    for short, suffix in [("t_ms", TIME_COL), ("sc", SC_COL), ("range", RANGE_COL)]:
        col = [h for h in header if h.endswith(suffix)]
        names[col[0]] = short
    data = pd.read_csv(path, sep="\t", skiprows=SKIPROWS, usecols=list(names))
    data = data.rename(columns=names).astype(float)
    device = [h for h in header if h.endswith(TIME_COL)][0].replace("_" + TIME_COL, "")
    return data, device


def load_cuts():
    path = os.path.join(OUT_DIR, "manual_exclusions.csv")
    cuts = {}
    if not os.path.exists(path):
        return cuts
    table = pd.read_csv(path)
    for row in table.itertuples():
        key = (row.participant.lower(), row.task)
        cuts.setdefault(key, []).append((min(row.start_s, row.end_s), max(row.start_s, row.end_s)))
    return cuts


def to_grid(t_ms, x, fs):
    # shimmer staps differ, not always exactly the same
    n = int(np.floor((t_ms[-1] - t_ms[0]) / 1000.0 * fs)) + 1
    t_grid = t_ms[0] + np.arange(n) * 1000.0 / fs
    return t_grid, np.interp(t_grid, t_ms, x)


def gap_mask(t_ms, t_grid, fs):
    missing = np.round(np.diff(t_ms) / (1000.0 / fs)) - 1
    mask = np.zeros(len(t_grid), dtype=bool)
    for i in np.flatnonzero(missing > GAP_SAMPLES):
        mask |= (t_grid > t_ms[i]) & (t_grid < t_ms[i + 1])
    return mask


def bridge(t_rel, x, cuts):
    x = x.copy()
    cut = np.zeros(len(x), dtype=bool)
    for a, b in cuts:
        cut |= (t_rel >= a) & (t_rel <= b)
    if cut.any() and (~cut).any():
        x[cut] = np.interp(t_rel[cut], t_rel[~cut], x[~cut])
    return x, cut


def find_scrs(sc, t_rel):
    peaks, _ = find_peaks(sc)
    rows = []
    previous = 0
    for peak in peaks:
        onset = previous + int(np.argmin(sc[previous:peak + 1]))
        rows.append({"onset_s": t_rel[onset], "peak_s": t_rel[peak],
                     "amplitude_us": float(sc[peak] - sc[onset]), "rise_time_s": (peak - onset) / PROC_FS})
        previous = peak
    return pd.DataFrame(rows, columns=["onset_s", "peak_s", "amplitude_us", "rise_time_s"])


def process_window(participant, task, part, fs, win_start, cuts):
    t_ms = part["t_ms"].to_numpy()
    sc = part["sc"].to_numpy()

    # 1. exact time grid, bridge the cut ranges, clean
    t_grid, sc_grid = to_grid(t_ms, sc, fs)
    gaps = gap_mask(t_ms, t_grid, fs)
    bridged, cut = bridge(t_grid / 1000.0 - win_start, sc_grid, cuts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = np.asarray(nk.eda_clean(bridged, sampling_rate=fs, method="neurokit"), dtype=float)

    # 2. resample to 16 Hz
    t16, clean16 = to_grid(t_grid, clean, PROC_FS)
    t_rel = t16 / 1000.0 - win_start
    cut16 = np.interp(t16, t_grid, cut.astype(float)) > 0
    gap16 = np.interp(t16, t_grid, gaps.astype(float)) > 0
    le0_16 = np.interp(t16, t_ms, (sc <= 0).astype(float)) > 0
    range16 = np.interp(t16, t_ms, part["range"].to_numpy())

    # 3. SCRs: trough to peak on the cleaned skin conductance
    scr = find_scrs(clean16, t_rel)
    scr.to_csv(os.path.join(OUT_DIR, "scr", f"{participant}_{task}_scr.csv"), index=False)
    np.savez_compressed(os.path.join(OUT_DIR, "signals", f"{participant}_{task}.npz"),
                        t_rel=t_rel, clean=clean16, cut=cut16, gap=gap16, le0=le0_16, range=range16)


def describe_window(part, win_start):
    # used in the check figures: showed median level and the largest jump between two samples
    t = part["t_ms"].to_numpy()
    sc = part["sc"].to_numpy()
    steps = np.abs(np.diff(sc))
    return {"used_duration_s": (t[-1] - t[0]) / 1000.0, "sc_median": float(np.median(sc)),
            "max_step_us": float(steps.max()), "max_step_at_s": float(t[int(np.argmax(steps))] / 1000.0 - win_start),
            "step_p999_us": float(np.percentile(steps, 99.9))}


def main():
    os.makedirs(os.path.join(OUT_DIR, "signals"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "scr"), exist_ok=True)
    cuts = load_cuts()
    rows = []
    for participant in list_participants():
        windows = load_windows(participant)
        path = find_shimmer_file(participant)
        if path is None:
            for task in TASKS:
                rows.append({"participant": participant, "task": task, "status": "no_file"})
            continue
        data, device = load_shimmer(path)
        fs = 1000.0 / np.median(np.diff(data["t_ms"].to_numpy()))

        for task in TASKS:
            w = windows[windows["task"] == task].iloc[0]
            win_start, win_end = w["start_abs_unix"], w["end_abs_unix"]
            lo = (win_start + TRIM_START_S) * 1000.0
            hi = win_end * 1000.0
            i0, i1 = np.searchsorted(data["t_ms"].to_numpy(), [lo, hi])
            part = data.iloc[i0:i1]

            row = {"participant": participant, "task": task, "device": device}
            if len(part) < 10 * fs:
                row["status"] = "outside_recording"
            else:
                row.update(describe_window(part, win_start))
                process_window(participant, task, part, fs, win_start, cuts.get((participant, task), []))
                row["status"] = "processed"
            rows.append(row)
        print(participant, device)

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "windows.csv"), index=False)


if __name__ == "__main__":
    main()
