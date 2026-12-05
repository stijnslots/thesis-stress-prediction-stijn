"""
Video features
Computes the AU, blink and head features per window from the frames in which the face was tracked.
"""

import os
import numpy as np
import pandas as pd

OPENFACE_DIR = "data/processed/video/openface"
OUT_DIR = "data/processed/video"
WINDOWS_DIR = "data/processed/synced"

TASKS = ["stroop", "arithmetic", "face_recall", "baseline"]
TRIM_START_S = 30.0
FPS = 30.0
MOTION_BIN_S = 0.2       # head motion is computed on 0.2 s means (frame-to-frame differences are mostly noise instead of real differences)
AUS_R = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12", "AU14", "AU15", "AU17", "AU20",
         "AU23", "AU25", "AU26", "AU45"]
AUS_C = AUS_R[:-1] + ["AU28", "AU45"]


def window_times(participant):
    # start and end of every window in seconds since the start of the video (from 01_sync.py)
    windows = pd.read_csv(os.path.join(WINDOWS_DIR, f"{participant}_task_windows.csv"))
    return {w.task: (w.start_video_s, w.end_video_s) for w in windows.itertuples()}


def load_participant(participant):
    parts = []
    for task in TASKS:
        path = os.path.join(OPENFACE_DIR, participant, f"{participant}_{task}.csv")
        if os.path.exists(path):
            parts.append(pd.read_csv(path, skipinitialspace=True))
    data = pd.concat(parts, ignore_index=True)
    data.columns = [c.strip() for c in data.columns]
    return data


def head_motion(t_rel, valid, frames):
    bins = np.floor(t_rel / MOTION_BIN_S).astype(int)
    d = pd.DataFrame({"bin": bins, "valid": valid,
                      "x": np.where(valid, frames["pose_Rx"], np.nan),
                      "y": np.where(valid, frames["pose_Ry"], np.nan),
                      "z": np.where(valid, frames["pose_Rz"], np.nan)})
    means = d.groupby("bin").agg(x=("x", "mean"), y=("y", "mean"), z=("z", "mean"), share=("valid", "mean"))
    means = means[means["share"] >= 0.5]    # needs at least 0.5 of the frames for the motion
    means = means.reindex(range(means.index.min(), means.index.max() + 1))
    step = np.sqrt(means["x"].diff() ** 2 + means["y"].diff() ** 2 + means["z"].diff() ** 2)
    return float(step.mean() / MOTION_BIN_S)


def features(frames, t_rel):
    valid = frames["success"].to_numpy() == 1
    minutes = valid.sum() / FPS / 60.0

    f = {"valid_s": valid.sum() / FPS, "success_share": valid.mean()}
    for au in AUS_R:
        f[f"{au}_r"] = float(frames[f"{au}_r"][valid].mean())
    for au in AUS_C:
        f[f"{au}_c"] = float(frames[f"{au}_c"][valid].mean())

    # blink = AU45 present switching from 0 to 1 between two valid frames
    au45 = frames["AU45_c"].to_numpy()
    pairs = valid[1:] & valid[:-1]
    f["blink_per_min"] = float(((au45[1:] == 1) & (au45[:-1] == 0) & pairs).sum() / minutes)

    for axis in ["x", "y", "z"]:
        f[f"head_r{axis}_sd"] = float(frames[f"pose_R{axis}"][valid].std(ddof=0))
    f["head_motion"] = head_motion(t_rel, valid, frames)
    return f


def main():
    participants = sorted(os.listdir(OPENFACE_DIR), key=lambda p: int(p[1:]) if p[1:].isdigit() else 0)
    participants = [p for p in participants if os.path.isdir(os.path.join(OPENFACE_DIR, p))]
    review = pd.read_csv(os.path.join(OUT_DIR, "manual_window_review.csv"))
    unusable = set(zip(review.loc[review["verdict"] == "unusable", "participant"],
                       review.loc[review["verdict"] == "unusable", "task"]))

    rows = []
    for participant in participants:
        data = load_participant(participant)
        t = data["video_time_s"].to_numpy()
        for task, (start, end) in window_times(participant).items():
            used = (t >= start + TRIM_START_S) & (t < end)
            if used.sum() < 2:
                continue
            frames = data[used].reset_index(drop=True).astype("float32").astype(float)
            t_rel = t[used] - start
            row = {"participant": participant, "task": task, "used_duration_s": end - start - TRIM_START_S}
            row.update(features(frames, t_rel))
            rows.append(row)
        print(participant)

    table = pd.DataFrame(rows)

    # windows judged unusable
    feature_cols = [c for c in table.columns if c not in ("participant", "task", "used_duration_s", "valid_s", "success_share")]
    bad = [(p, t) in unusable for p, t in zip(table["participant"], table["task"])]
    table.loc[bad, feature_cols] = np.nan

    table = table.rename(columns={c: "video_" + c.lower() for c in table.columns if c not in ("participant", "task")})
    table.to_csv(os.path.join(OUT_DIR, "video_features.csv"), index=False)
    print(f"{len(table)} windows -> {os.path.join(OUT_DIR, 'video_features.csv')}")


if __name__ == "__main__":
    main()
