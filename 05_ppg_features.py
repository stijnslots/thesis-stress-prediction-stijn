"""
PPG features
Computes the HRV features per window from the accepted RR intervals.
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import lombscargle

OUT_DIR = "data/processed/ppg"
FREQ_STEP = 0.001
FREQS = np.arange(0.003, 0.5 + 1e-9, FREQ_STEP)
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.4)


def valid_intervals(rr, cuts):
    # an interval is valid when it does not overlap a range that was cut in the visual check
    valid = np.ones(len(rr), dtype=bool)
    for a, b in cuts:
        valid &= ~((rr["t_end_s"].to_numpy() > a) & (rr["t_start_s"].to_numpy() < b))
    return valid


def lomb_bands(t_s, rr_ms):
    # Lomb-Scargle periodogram on the valid intervals at their own times (Methods)
    if len(rr_ms) < 10:
        return np.nan, np.nan
    power = lombscargle(t_s, rr_ms - rr_ms.mean(), 2 * np.pi * FREQS, normalize=False)
    psd = 2.0 * power * (rr_ms.sum() / 1000.0) / len(rr_ms)
    lf = float(psd[(FREQS >= LF_BAND[0]) & (FREQS < LF_BAND[1])].sum() * FREQ_STEP)
    hf = float(psd[(FREQS >= HF_BAND[0]) & (FREQS < HF_BAND[1])].sum() * FREQ_STEP)
    return lf, hf


def features(rr, valid):
    r = rr["rr_ms"].to_numpy(dtype=float)
    t = rr["t_end_s"].to_numpy(dtype=float)
    pairs = valid[1:] & valid[:-1]          # correct differences only between two valid intervals
    diff = np.diff(r)[pairs]
    v = r[valid]

    f = {}
    f["valid_s"] = v.sum() / 1000.0
    f["pairs_s"] = r[1:][pairs].sum() / 1000.0
    f["mean_rr"] = v.mean() if len(v) else np.nan
    f["sdnn"] = v.std(ddof=1) if len(v) > 2 else np.nan
    rmssd = np.sqrt(np.mean(diff ** 2)) if len(diff) >= 2 else np.nan
    f["ln_rmssd"] = np.log(rmssd) if rmssd > 0 else np.nan
    f["pnn50"] = 100.0 * np.mean(np.abs(diff) > 50) if len(diff) >= 2 else np.nan
    lf, hf = lomb_bands(t[valid], v)
    f["lf"] = lf
    f["ln_hf"] = np.log(hf) if hf and hf > 0 else np.nan
    f["lf_hf"] = lf / hf if hf and hf > 0 else np.nan
    return f


def main():
    windows = pd.read_csv(os.path.join(OUT_DIR, "windows.csv"))
    exclusions = pd.read_csv(os.path.join(OUT_DIR, "manual_exclusions.csv"))
    review = pd.read_csv(os.path.join(OUT_DIR, "manual_window_review.csv"))
    unusable = set(zip(review.loc[review["verdict"] == "unusable", "participant"],
                       review.loc[review["verdict"] == "unusable", "task"]))

    rows = []
    for w in windows[windows["status"] == "processed"].itertuples():
        p, task = w.participant, w.task
        rr = pd.read_csv(os.path.join(OUT_DIR, "rr", f"{p}_{task}.csv"))
        e = exclusions[(exclusions["participant"] == p) & (exclusions["task"] == task)]
        cuts = [(min(a, b), max(a, b)) for a, b in zip(e["start_s"], e["end_s"])]
        row = {"participant": p, "task": task, "used_duration_s": w.used_duration_s}
        row.update(features(rr, valid_intervals(rr, cuts)))
        rows.append(row)

    table = pd.DataFrame(rows)

    # windows judged unusable in the visual check
    feature_cols = ["mean_rr", "sdnn", "ln_rmssd", "pnn50", "lf", "ln_hf", "lf_hf"]
    bad = [(p, t) in unusable for p, t in zip(table["participant"], table["task"])]
    table.loc[bad, feature_cols] = np.nan

    table = table.rename(columns={c: "ppg_" + c for c in table.columns if c not in ("participant", "task")})
    table.to_csv(os.path.join(OUT_DIR, "ppg_features.csv"), index=False)
    print(f"{len(table)} windows -> {os.path.join(OUT_DIR, 'ppg_features.csv')}")


if __name__ == "__main__":
    main()
