"""
PPG preprocessing
Cleans the PPG signal, detects peaks, correct missed and extra peaks and writes the RR intervals.
"""

import glob
import importlib
import os
import warnings
import neurokit2 as nk
import numpy as np
import pandas as pd

RAW_DIR = "data/raw/ppg"
WINDOWS_DIR = "data/processed/synced"
OUT_DIR = "data/processed/ppg"

TASKS = ["stroop", "arithmetic", "face_recall", "baseline"]
TRIM_START_S = 30.0      # first 30 s of every window trimmed
FS = 128                 # Hz (setting Shimmer)
RR_RANGE_MS = (375.0, 2000.0)

SKIPROWS = [0, 2]
TIME_COL = "Timestamp_Unix_CAL"
PPG_COL = "PPG_A13_CAL"

# Kubios artefact detection (Lipponen & Tarvainen, 2019), NeuroKit2 default settings (see Methods)
KUBIOS = {"c1": 0.13, "c2": 0.17, "alpha": 5.2, "window_width": 91, "medfilt_order": 11}
FIX = importlib.import_module("neurokit2.signal.signal_fixpeaks")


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
    time_col = [h for h in header if h.endswith(TIME_COL)][0]
    device = time_col.replace("_" + TIME_COL, "")
    ppg_col = [h for h in header if h.endswith(PPG_COL)]
    if len(ppg_col) == 0:
        return None, device
    data = pd.read_csv(path, sep="\t", skiprows=SKIPROWS, usecols=[time_col, ppg_col[0]])
    data = data.rename(columns={time_col: "t_ms", ppg_col[0]: "ppg"}).astype(float)
    return data, device


def to_grid(t_ms, peaks):
    # peak positions on the 128 Hz time grid, so a missing sample still counts as elapsed time
    return np.round((t_ms[peaks] - t_ms[0]) / 1000.0 * FS).astype(int)


def from_grid(t_ms, grid):
    t_peak = t_ms[0] + np.asarray(grid, dtype=float) * 1000.0 / FS
    idx = np.clip(np.searchsorted(t_ms, t_peak), 1, len(t_ms) - 1)
    left_closer = (t_peak - t_ms[idx - 1]) < (t_ms[idx] - t_peak)
    return np.where(left_closer, idx - 1, idx).astype(int)


def correct_peaks(grid_peaks):
    # remove extra peaks and fill a single missed beat at the midpoint. No peak is moved (see Methods)
    peaks = np.asarray(grid_peaks, dtype=float)
    n_previous = None
    for _ in range(100):
        artifacts, _ = FIX._find_artifacts(peaks, sampling_rate=FS, **KUBIOS)
        extra, missed = list(artifacts["extra"]), list(artifacts["missed"])
        n = len(extra) + len(missed)
        if n == 0 or (n_previous is not None and n >= n_previous):
            break
        if extra:
            peaks = FIX._correct_extra(extra, peaks)
            missed = FIX._update_indices(extra, missed, -1)
        if missed:
            peaks = FIX._correct_missed(missed, peaks)
        n_previous = n
    return peaks


def kubios_flags(t_ms, peaks):
    # intervals that touch a peak the Kubios detection still flags (only used in the check figures)
    n_rr = len(peaks) - 1
    flag = np.zeros(max(n_rr, 0), dtype=bool)
    if len(peaks) < 3:
        return flag
    artifacts, _ = FIX._find_artifacts(to_grid(t_ms, peaks).astype(float), sampling_rate=FS, **KUBIOS)
    for kind in ["ectopic", "missed", "extra", "longshort"]:
        for p in artifacts[kind]:
            for i in (int(p) - 1, int(p)):
                if 0 <= i < n_rr:
                    flag[i] = True
    return flag


def process_window(participant, task, t_ms, x, win_start):
    # 1. clean and detect peaks (Elgendi et al., 2013, NeuroKit2 defaults)
    clean = np.asarray(nk.ppg_clean(x, sampling_rate=FS, method="elgendi"), dtype=float)
    raw_peaks = np.asarray(nk.ppg_findpeaks(clean, sampling_rate=FS, method="elgendi")["PPG_Peaks"], dtype=int)

    # 2. correct extra and missed peaks
    peaks = raw_peaks
    if len(raw_peaks) >= 3:
        grid = correct_peaks(to_grid(t_ms, raw_peaks))
        grid = np.unique(np.round(grid).astype(int))
        peaks = np.unique(from_grid(t_ms, grid))

    # 3. pulse quality per sample (template matching on the detected peaks, only used in the check figures)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quality = np.asarray(nk.ppg_quality(clean, peaks=raw_peaks, sampling_rate=FS, method="templatematch"), dtype=float)

    # 4. intervals
    t_rel = t_ms / 1000.0 - win_start
    start, end = peaks[:-1], peaks[1:]
    inserted_peak = ~np.isin(peaks, raw_peaks)
    rr_ms = np.diff(t_ms[peaks])
    rr = pd.DataFrame({
        "t_start_s": t_rel[start],
        "t_end_s": t_rel[end],
        "rr_ms": rr_ms,
        "inserted": inserted_peak[:-1] | inserted_peak[1:],
        "kubios_flag": kubios_flags(t_ms, peaks),
        "in_range": (rr_ms >= RR_RANGE_MS[0]) & (rr_ms <= RR_RANGE_MS[1]),
        "q_min": [np.nanmin(quality[a:b]) for a, b in zip(start, end)],
    })
    rr.to_csv(os.path.join(OUT_DIR, "rr", f"{participant}_{task}.csv"), index=False)

    removed = raw_peaks[~np.isin(raw_peaks, peaks)]
    np.savez_compressed(os.path.join(OUT_DIR, "signals", f"{participant}_{task}.npz"),
                        t_rel=t_rel, clean=clean, peaks=t_rel[peaks], inserted=t_rel[peaks[inserted_peak]],
                        removed=t_rel[removed], raw_rr_t=t_rel[raw_peaks[:-1]], raw_rr_ms=np.diff(t_ms[raw_peaks]))
    return len(raw_peaks), len(peaks)


def main():
    os.makedirs(os.path.join(OUT_DIR, "rr"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "signals"), exist_ok=True)
    rows = []
    for participant in list_participants():
        windows = load_windows(participant)
        path = find_shimmer_file(participant)
        data, device = (None, "") if path is None else load_shimmer(path)

        for task in TASKS:
            row = {"participant": participant, "task": task, "device": device}
            if path is None:
                row["status"] = "no_file"
            elif data is None:
                row["status"] = "no_ppg_channel"
            else:
                w = windows[windows["task"] == task].iloc[0]
                win_start, win_end = w["start_abs_unix"], w["end_abs_unix"]
                t = data["t_ms"].to_numpy()
                i0, i1 = np.searchsorted(t, [(win_start + TRIM_START_S) * 1000.0, win_end * 1000.0])
                if i1 - i0 < 2:
                    row["status"] = "outside_recording"
                else:
                    t_ms, x = t[i0:i1], data["ppg"].to_numpy()[i0:i1]
                    row["used_duration_s"] = (t_ms[-1] - t_ms[0]) / 1000.0
                    row["n_peaks_raw"], row["n_peaks"] = process_window(participant, task, t_ms, x, win_start)
                    row["status"] = "processed"
            rows.append(row)
        print(participant, device)

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "windows.csv"), index=False)


if __name__ == "__main__":
    main()
