"""
GSR features
Computes the SCL and SCR features per window, using only the SCRs above the thresholds.
"""

import os
import numpy as np
import pandas as pd

OUT_DIR = "data/processed/gsr"
PROC_FS = 16

FA_FLOOR_US = 0.01       # SCR amplitude at least 0.01 uS
FA_PERCENT = 1.9         # and at least 1.9% of the skin conductance at its onset (Methods)
IGNORE_TOL_S = 0.5


def counted_scrs(scr, t_rel, clean):
    amp = scr["amplitude_us"].to_numpy(float)
    sc_onset = np.interp(scr["onset_s"].to_numpy(float), t_rel, clean)
    relative = amp / np.clip(sc_onset, 1e-3, None)
    return scr[(amp >= FA_FLOOR_US) & (relative >= FA_PERCENT / 100.0)]


def drop_ignored(scr, ignore_times):
    if len(ignore_times) == 0 or len(scr) == 0:
        return scr
    peaks = scr["peak_s"].to_numpy(float)
    near = (np.abs(peaks[:, None] - ignore_times[None, :]) <= IGNORE_TOL_S).any(axis=1)
    return scr[~near]


def valid_mask(t_rel, cut, cuts):
    valid = ~cut
    for a, b in cuts:
        valid &= ~((t_rel >= a) & (t_rel <= b))
    return valid


def features(t_rel, clean, scr, valid):
    minutes = valid.sum() / PROC_FS / 60.0
    index = lambda col: np.clip(np.round((scr[col].to_numpy() - t_rel[0]) * PROC_FS).astype(int), 0, len(t_rel) - 1)
    if len(scr):
        scr = scr[valid[index("peak_s")] & valid[index("onset_s")]]
    sc_onset = np.interp(scr["onset_s"].to_numpy(float), t_rel, clean)
    has_scr = len(scr) > 0

    f = {}
    f["valid_s"] = valid.sum() / PROC_FS
    f["scl_mean"] = float(clean[valid].mean())
    f["scl_slope"] = float(np.polyfit(t_rel[valid] / 60.0, clean[valid], 1)[0])
    f["scl_sd"] = float(clean[valid].std(ddof=1))
    f["n_scr"] = len(scr)
    f["scr_per_min"] = len(scr) / minutes
    # no SCR in the window: amplitude and rise time are 0 (Methods)
    f["scr_amp_mean"] = float(scr["amplitude_us"].mean()) if has_scr else 0.0
    f["scr_amp_max"] = float(scr["amplitude_us"].max()) if has_scr else 0.0
    f["scr_amp_sum_per_min"] = float(scr["amplitude_us"].sum()) / minutes
    f["scr_amp_rel_mean"] = float(np.mean(100.0 * scr["amplitude_us"].to_numpy(float) / sc_onset)) if has_scr else 0.0
    f["scr_rise_mean"] = float(scr["rise_time_s"].mean()) if has_scr else 0.0
    f["scr_rise_sum_per_min"] = float(scr["rise_time_s"].sum()) / minutes
    return f


def main():
    windows = pd.read_csv(os.path.join(OUT_DIR, "windows.csv"))
    exclusions = pd.read_csv(os.path.join(OUT_DIR, "manual_exclusions.csv"))
    ignore = pd.read_csv(os.path.join(OUT_DIR, "manual_scr_ignore.csv"))
    review = pd.read_csv(os.path.join(OUT_DIR, "manual_window_review.csv"))
    unusable = set(zip(review.loc[review["verdict"] == "unusable", "participant"],
                       review.loc[review["verdict"] == "unusable", "task"]))

    rows = []
    for w in windows[windows["status"] == "processed"].itertuples():
        p, task = w.participant, w.task
        signal = np.load(os.path.join(OUT_DIR, "signals", f"{p}_{task}.npz"))
        t_rel, clean, cut = signal["t_rel"], signal["clean"], signal["cut"]
        scr = pd.read_csv(os.path.join(OUT_DIR, "scr", f"{p}_{task}_scr.csv"))

        scr = counted_scrs(scr, t_rel, clean)
        ignore_times = ignore.loc[(ignore["participant"] == p) & (ignore["task"] == task), "peak_s"].to_numpy(float)
        scr = drop_ignored(scr, ignore_times)
        e = exclusions[(exclusions["participant"] == p) & (exclusions["task"] == task)]
        cuts = [(min(a, b), max(a, b)) for a, b in zip(e["start_s"], e["end_s"])]
        valid = valid_mask(t_rel, cut, cuts)

        row = {"participant": p, "task": task, "used_duration_s": w.used_duration_s}
        row.update(features(t_rel, clean, scr, valid))
        rows.append(row)

    table = pd.DataFrame(rows)

    # windows judged unusable in the visual check so kept away
    feature_cols = [c for c in table.columns if c not in ("participant", "task", "used_duration_s", "valid_s")]
    bad = [(p, t) in unusable for p, t in zip(table["participant"], table["task"])]
    table.loc[bad, feature_cols] = np.nan

    table = table.rename(columns={c: "gsr_" + c for c in table.columns if c not in ("participant", "task")})
    table.to_csv(os.path.join(OUT_DIR, "gsr_features.csv"), index=False)
    print(f"{len(table)} windows -> {os.path.join(OUT_DIR, 'gsr_features.csv')}")


if __name__ == "__main__":
    main()
