"""
Video Check
Makes the AU check sheets for 10 random participants and counts the outcomes. (See methods for rules)
"""

import os
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OPENFACE_DIR = "data/processed/video/openface"
VIDEO_DIR = "data/raw/video"
OUT_DIR = "data/processed/video"

# the 10 participants drawn at random for the check
CHECKED = ["p17", "p25", "p27", "p39", "p43", "p45", "p65", "p67", "p69", "p74"]
TRIM_START_S = 30.0
AUS = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23",
       "AU25", "AU26", "AU45"]
N = 6                    # frames per row
MIN_GAP_S = 2.0          # chosen frames are at least 2 s apart, otherwise can be the same AU
MIN_CONF = 0.9           # only above 0.9 used
HALF = 240               # half the size of the square cut around the face (in a 1080p frame)


def load_frames(participant):
    log = pd.read_csv(os.path.join(OPENFACE_DIR, "log.csv"))
    log = log[log["participant"] == participant].drop_duplicates("task", keep="last")
    parts = []
    for w in log.itertuples():
        d = pd.read_csv(os.path.join(OPENFACE_DIR, participant, f"{participant}_{w.task}.csv"))
        d = d[(d["video_time_s"] >= w.win_start_s + TRIM_START_S) & (d["video_time_s"] < w.win_end_s)]
        parts.append(d.assign(task=w.task, fx=w.fx, fy=w.fy, cx=w.cx, cy=w.cy, scale=w.scale, crop_w=w.crop_w))
    frames = pd.concat(parts)
    return frames[(frames["success"] == 1) & (frames["confidence"] >= MIN_CONF)]


def pick(frames, column, highest):
    chosen = []
    for _, r in frames.sort_values(column, ascending=not highest).iterrows():
        if all(abs(r.video_time_s - c.video_time_s) >= MIN_GAP_S for c in chosen):
            chosen.append(r)
        if len(chosen) == N:
            break
    return chosen


def face_centre(r):
    # head position from OpenFace (in the small cropped clip) projected back into the original video
    source_w = round(540 / r.scale * 16 / 9)
    x = (r.fx * r.pose_Tx / r.pose_Tz + r.cx) / r.scale + (source_w - r.crop_w) / 2
    y = (r.fy * r.pose_Ty / r.pose_Tz + r.cy) / r.scale
    return int(x), int(y)


def grab(cap, t, centre):
    # one frame from the original video, cut to a square around the face, so only see the face
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, img = cap.read()
    if not ok:
        return np.zeros((320, 320, 3), np.uint8)
    x, y = centre
    half = int(round(HALF * img.shape[0] / 1080))
    img = img[max(y - half, 0):y + half, max(x - half, 0):x + half]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (320, int(320 * img.shape[0] / max(img.shape[1], 1))))


def figures(participant):
    frames = load_frames(participant)
    out = os.path.join(OUT_DIR, "check_frames", participant)
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f"{participant}.mp4"))

    for au in AUS:
        column = f"{au}_r"
        fig, axes = plt.subplots(2, N, figsize=(2.2 * N, 6.2))
        for row, highest in enumerate([True, False]):
            for k, r in enumerate(pick(frames, column, highest)):
                axes[row, k].imshow(grab(cap, r.video_time_s, face_centre(r)))
                axes[row, k].set_title(f"{r.task} {r.video_time_s:.1f} s\n{au} = {r[column]:.2f}", fontsize=7)
            for ax in axes[row]:
                ax.axis("off")
        fig.suptitle(f"{participant} {au}: top = highest intensity, bottom = lowest intensity",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{participant}_{au}.png"), dpi=90)
        plt.close(fig)

    cap.release()


def summary():
    check = pd.read_csv(os.path.join(OUT_DIR, "au_check.csv"))
    check = check[check["participant"].isin(CHECKED)]
    check["judgement"] = check["oordeel"].map({"klopt": "correct", "klopt niet": "incorrect", "twijfel": "doubtful"})
    counts = check.pivot_table(index="au", columns="judgement", values="participant", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=["correct", "incorrect", "doubtful"], fill_value=0)
    counts["decision"] = np.where(counts["incorrect"] > counts["correct"], "excluded", "kept")
    counts.to_csv(os.path.join(OUT_DIR, "au_check_summary.csv"))
    print(counts)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "figures":
        figures(sys.argv[2])
    elif sys.argv[1:] == ["summary"]:
        summary()
    else:
        print(__doc__)
