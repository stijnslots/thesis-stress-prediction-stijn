"""
Features EDA
Merges the GSR, PPG and video features with the ratings and questionnaire, subtracts the baseline, selects the final sample and computes the numbers for the EDA.

1. Stress ratings (PsychoPy) and PSS-10, age and gender (Qualtrics)
2. One feature table: GSR + PPG + video, and every task feature minus the baseline of the same participant
3. Final sample: participants with all features and a rating for all three tasks
4. Exploratory data analysis of the final sample
"""

import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RAW = "data/raw"
PROCESSED = "data/processed"
OUT_DIR = "data/processed/features"
EDA_DIR = "data/processed/eda"

TASKS = ["stroop", "arithmetic", "face_recall"]
TRIM_START_S = 30.0
RATING_COLS = {"stroop": "key_resp_11.keys", "arithmetic": "key_resp_13.keys", "face_recall": "key_resp_14.keys"}
PSS_ITEMS = [f"Perceived_stress _{i}" for i in range(1, 11)]
PSS_REVERSE = [4, 5, 7, 8]
SEED = 1
N_BOOT = 1000

# features used in the models (Table A2)
GSR = ["gsr_scl_mean", "gsr_scl_slope", "gsr_scl_sd", "gsr_scr_per_min", "gsr_scr_amp_mean", "gsr_scr_amp_max",
       "gsr_scr_amp_sum_per_min", "gsr_scr_rise_mean", "gsr_scr_rise_sum_per_min"]
PPG = ["ppg_mean_rr", "ppg_ln_rmssd", "ppg_pnn50", "ppg_sdnn", "ppg_ln_hf", "ppg_lf", "ppg_lf_hf"]
AUS = ["au01", "au02", "au04", "au05", "au06", "au07", "au12", "au14", "au17", "au20", "au25", "au26", "au45"]   
# 13 AUs kept after the visual check, see results in Thesis
VIDEO = [f"video_{a}_r" for a in AUS] + [f"video_{a}_c" for a in AUS] + \
        ["video_blink_per_min", "video_head_motion", "video_head_rx_sd", "video_head_ry_sd", "video_head_rz_sd"]
FEATURES = GSR + PPG + VIDEO

# recommended minimum duration per PPG feature (Table A3)
RECOMMENDED_S = {"ppg_mean_rr": ("ppg_valid_s", 10), "ppg_ln_rmssd": ("ppg_pairs_s", 10), "ppg_sdnn": ("ppg_valid_s", 30),
                 "ppg_ln_hf": ("ppg_valid_s", 60), "ppg_pnn50": ("ppg_pairs_s", 60), "ppg_lf": ("ppg_valid_s", 120),
                 "ppg_lf_hf": ("ppg_valid_s", 180)}


def by_number(table):
    return table.assign(n=table["participant"].str[1:].astype(int)).sort_values("n", kind="stable").drop(columns="n")


# 1. Ratings and questionnaire
def load_ratings():
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "psychopy", "*.csv"))):
        m = re.match(r"(p\d+)_", os.path.basename(f))
        if not m:
            continue
        log = pd.read_csv(f, usecols=lambda c: c in RATING_COLS.values())
        for task, col in RATING_COLS.items():
            values = pd.to_numeric(log[col], errors="coerce").dropna() if col in log else pd.Series(dtype=float)
            rows.append({"participant": m.group(1), "task": task,
                         "rating": float(values.iloc[-1]) if len(values) else np.nan})
    return by_number(pd.DataFrame(rows))


def load_questionnaire():
    q = pd.read_csv(os.path.join(RAW, "qualtrics", "NERVE_background.csv"), skiprows=[1, 2])
    q.columns = [c.strip() for c in q.columns]
    number = q["participantNumber"].astype(str).str.strip()
    test_rows = q["participantNumber"].isna() | (number.str.lower() == "wrong") | (q["Finished"] == 0)
    q = q[~test_rows].copy()
    q["participant"] = ["p" + re.search(r"(\d+)$", str(x).strip().lower()).group(1) for x in q["participantNumber"]]

    # Qualtrics coded the answers 1-5 instead of 0-4 see PSS-10 rules
    items = q[PSS_ITEMS] - 1
    for i in PSS_REVERSE:
        items[f"Perceived_stress _{i}"] = 4 - items[f"Perceived_stress _{i}"]
    q["pss10"] = items.sum(axis=1, skipna=False)
    q["gender"] = q["Gender"].map({1.0: "female", 2.0: "male"})
    q["age"] = q["Age"]
    items.index = q["participant"].to_numpy()
    return by_number(q[["participant", "age", "gender", "pss10"]]), items.dropna()


def cronbach_alpha(x):
    x = np.asarray(x, float)
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / x.sum(axis=1).var(ddof=1))


# 2. Feature table
def feature_table():
    gsr = pd.read_csv(os.path.join(PROCESSED, "gsr", "gsr_features.csv"))
    ppg = pd.read_csv(os.path.join(PROCESSED, "ppg", "ppg_features.csv"))
    video = pd.read_csv(os.path.join(PROCESSED, "video", "video_features.csv"))
    ids = [os.path.basename(f).split("_")[0] for f in glob.glob(os.path.join(PROCESSED, "synced", "*_task_windows.csv"))]
    table = pd.DataFrame([(p, t) for p in ids for t in TASKS + ["baseline"]], columns=["participant", "task"])
    for part in [gsr, ppg, video]:
        table = table.merge(part, on=["participant", "task"], how="left")
    for feature, (col, seconds) in RECOMMENDED_S.items():
        table[feature + "_short"] = ((table[col] < seconds) & table[feature].notna()).astype(int)
    return by_number(table)


def baseline_corrected(table):
    base = table[table["task"] == "baseline"].set_index("participant")
    tasks = table[table["task"] != "baseline"].copy()
    for f in FEATURES:
        tasks[f + "_bc"] = tasks[f].to_numpy() - base[f].reindex(tasks["participant"]).to_numpy()
    return tasks


# 3. Final sample
def final_sample(tasks, ratings):
    data = tasks.merge(ratings, on=["participant", "task"], how="left")
    needed = FEATURES + [f + "_bc" for f in FEATURES] + ["rating"]
    complete = data[needed].notna().all(axis=1).groupby(data["participant"]).sum() == len(TASKS)
    return data[data["participant"].isin(complete[complete].index)].reset_index(drop=True)


# 4. EDA
def exclusion_reasons(final_ids):
    reasons = {}
    status_text = {"no_file": "No Shimmer file", "outside_recording": "Shimmer recording does not cover the session",
                   "no_ppg_channel": "Device without PPG channel"}
    review_text = {"gsr": "Unusable GSR (visual inspection)", "ppg": "Unusable PPG in all windows (visual inspection)",
                   "video": "Unusable video (visual inspection) – video frozen"}
    for modality in ["gsr", "ppg"]:
        windows = pd.read_csv(os.path.join(PROCESSED, modality, "windows.csv"))
        for w in windows[windows["status"] != "processed"].itertuples():
            reasons.setdefault((w.participant, modality), status_text[w.status])
    for modality in ["gsr", "ppg", "video"]:
        review = pd.read_csv(os.path.join(PROCESSED, modality, "manual_window_review.csv"))
        for r in review[review["verdict"] == "unusable"].itertuples():
            reasons.setdefault((r.participant, modality), review_text[modality])
    rows = []
    for p in sorted({p for p, _ in reasons} - set(final_ids), key=lambda s: int(s[1:])):
        rows.append({"participant": p, **{m.upper(): reasons.get((p, m), "") for m in ["gsr", "ppg", "video"]}})
    return pd.DataFrame(rows)


def bootstrap_ci(fun, data, n):
    index = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    values = [fun(data[i]) for i in index]
    return np.nanpercentile(values, [2.5, 97.5])


def eda(table, final, questionnaire, pss_items):
    os.makedirs(EDA_DIR, exist_ok=True)
    ids = sorted(final["participant"].unique(), key=lambda s: int(s[1:]))
    lines = []

    # sample
    # usable when all four windows are available
    usable = {m: int((table[c].notna().groupby(table["participant"]).sum() == 4).sum())
              for m, c in [("GSR", "gsr_scl_mean"), ("PPG", "ppg_mean_rr"), ("Video", "video_au01_r")]}
    q = questionnaire[questionnaire["participant"].isin(ids)]
    lines.append(f"participants: {table['participant'].nunique()}, questionnaire completed: {len(questionnaire)}")
    lines.append(f"usable data per modality: {usable}")
    lines.append(f"final sample: {len(ids)} participants, {len(final)} task windows, "
                 f"{q['gender'].value_counts().to_dict()}, age M = {q['age'].mean():.1f}, SD = {q['age'].std():.1f}")
    exclusion_reasons(ids).to_csv(os.path.join(EDA_DIR, "exclusion_reasons.csv"), index=False)

    # window durations (after the first 30 s were removed)
    windows = pd.concat([pd.read_csv(f, usecols=["participant", "task", "duration_s"])
                         for f in glob.glob(os.path.join(PROCESSED, "synced", "*_task_windows.csv"))])
    windows = windows[windows["participant"].isin(ids)]
    windows["used_s"] = windows["duration_s"] - TRIM_START_S
    task_windows = windows[windows["task"] != "baseline"]
    durations = task_windows.groupby("task")["used_s"].agg(["mean", "std", "min", "max"]).round(1)
    durations.to_csv(os.path.join(EDA_DIR, "window_durations.csv"))
    lines.append(f"baseline windows: {windows.loc[windows['task'] == 'baseline', 'used_s'].mean():.1f} s")
    lines.append(f"task windows: M = {task_windows['used_s'].mean():.1f} s, SD = {task_windows['used_s'].std():.1f}, "
                 f"range {task_windows['used_s'].min():.1f}-{task_windows['used_s'].max():.1f}")
    lines.append(durations.to_string())

    # signal quality: valid signal as a share of the window
    t = table[table["participant"].isin(ids)].merge(windows[["participant", "task", "used_s"]], on=["participant", "task"])
    gsr_share = t["gsr_valid_s"] / t["used_s"]
    ppg_share = t["ppg_valid_s"] / t["used_s"]
    is_base = t["task"] == "baseline"
    lines.append(f"GSR: valid {100 * gsr_share.mean():.1f}%, windows without SCR: "
                 f"{int(((t['gsr_n_scr'] == 0) & ~is_base).sum())} task, {int(((t['gsr_n_scr'] == 0) & is_base).sum())} baseline")
    lines.append(f"PPG: valid {100 * ppg_share.mean():.1f}%, below 90%: {int(((ppg_share < 0.9) & ~is_base).sum())} task, "
                 f"{int(((ppg_share < 0.9) & is_base).sum())} baseline, lowest {100 * ppg_share.min():.1f}%")
    short = {f: t.groupby("task")[f + "_short"].sum().to_dict() for f in RECOMMENDED_S if t[f + "_short"].sum() > 0}
    lines.append(f"PPG features below their recommended duration: {short}")
    lines.append(f"Video: frames tracked {100 * t['video_success_share'].mean():.1f}%")

    # stress ratings
    lines.append("stress ratings per task:")
    lines.append(final.groupby("task")["rating"].agg(["mean", "std", "min", "max"]).round(2).to_string())
    classes = pd.cut(final["rating"], [-0.5, 2.5, 5.5, 9.5], labels=["low", "medium", "high"]).value_counts()
    lines.append(f"classes: {classes.to_dict()}")

    # PSS-10
    pss = q.set_index("participant")["pss10"]
    lines.append(f"PSS-10: range {pss.min():.0f}-{pss.max():.0f}, M = {pss.mean():.1f}, SD = {pss.std():.1f}")
    items = pss_items[pss_items.index.isin(ids)].to_numpy()
    low, high = bootstrap_ci(cronbach_alpha, items, len(items))
    lines.append(f"Cronbach's alpha = {cronbach_alpha(items):.2f}, 95% CI [{low:.2f}, {high:.2f}]")
    mean_rating = final.groupby("participant")["rating"].mean()
    pair = np.column_stack([pss.reindex(mean_rating.index).to_numpy(), mean_rating.to_numpy()])
    rho = lambda v: spearmanr(v[:, 0], v[:, 1])[0]
    low, high = bootstrap_ci(rho, pair, len(pair))
    lines.append(f"Spearman PSS-10 vs mean rating: rho = {rho(pair):.2f}, 95% CI [{low:.2f}, {high:.2f}]")

    with open(os.path.join(EDA_DIR, "eda_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ratings = load_ratings()
    questionnaire, pss_items = load_questionnaire()
    table = feature_table()
    tasks = baseline_corrected(table)
    final = final_sample(tasks, ratings)

    ratings.to_csv(os.path.join(OUT_DIR, "ratings.csv"), index=False)
    questionnaire.to_csv(os.path.join(OUT_DIR, "questionnaire.csv"), index=False)
    table.to_csv(os.path.join(OUT_DIR, "features_per_window.csv"), index=False)
    final[["participant", "task", "rating"] + FEATURES + [f + "_bc" for f in FEATURES]].to_csv(
        os.path.join(OUT_DIR, "final_sample.csv"), index=False)
    eda(table, final, questionnaire, pss_items)


if __name__ == "__main__":
    main()
