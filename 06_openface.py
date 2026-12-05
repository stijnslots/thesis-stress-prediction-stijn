"""
OpenFace Run

Runs OpenFace 2.2.0 on the four windows of every participant.
OpenFace can be found at: https://github.com/TadasBaltrusaitis/OpenFace

Per participant:
    1. Every window (baseline and three tasks) is cut from the session video, using the video times from 01_sync.py,
       with 5 s extra on both sides. It is reduced to 30 frames per second, cropped around the face
       (centre 960 px of the 1920 px width) and scaled by 0.5.
    2. The four clips are joined into one clip, so OpenFace calibrates its AU estimates once for the whole person.
    3. OpenFace writes AUs, gaze and head pose per frame. The output is split back into the four windows.
"""

import csv
import os
import subprocess
import sys
import cv2
import imageio_ffmpeg
import pandas as pd

OPENFACE_EXE = "OpenFace_2.2.0_win_x64/FeatureExtraction.exe"
VIDEO_DIR = "data/raw/video"
WINDOWS_DIR = "data/processed/synced"
OUT_DIR = "data/processed/video/openface"

TASKS = ["stroop", "arithmetic", "face_recall", "baseline"]
MARGIN_S = 5.0           # extra video before and after every window (the OBS log is in whole seconds)
FPS = 30
WIDTH, HEIGHT = 1920, 1080
CROP = 960               # width of the centred crop
SCALE = 0.5
CAMERA = {"fx": 1637.0, "fy": 1637.0, "cx": 960.0, "cy": 540.0}   # camera parameters 1920x1080
LOG_COLS = ["participant", "task", "clip_start_s", "clip_end_s", "win_start_s", "win_end_s",
            "fx", "fy", "cx", "cy", "crop_w", "scale", "n_rows"]


def window_times(participant):
    # start and end of every window in seconds since the start of the video (from 01_sync.py)
    windows = pd.read_csv(os.path.join(WINDOWS_DIR, f"{participant}_task_windows.csv"))
    return {w.task: (w.start_video_s, w.end_video_s) for w in windows.itertuples()}


def camera_parameters():
    # the camera parameters have to follow the crop and the scaling, otherwise head pose and gaze are wrong. Also cropping will speed it up
    x_offset = (WIDTH - CROP) / 2.0
    return {"fx": CAMERA["fx"] * SCALE, "fy": CAMERA["fy"] * SCALE,
            "cx": (CAMERA["cx"] - x_offset) * SCALE, "cy": CAMERA["cy"] * SCALE}


def n_frames(clip):
    cap = cv2.VideoCapture(clip)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def cut_clip(video, start, end, clip):
    out_w = int(round(CROP * SCALE)) // 2 * 2
    out_h = int(round(HEIGHT * SCALE)) // 2 * 2
    video_filter = f"crop={CROP}:{HEIGHT}:{int((WIDTH - CROP) / 2)}:0,scale={out_w}:{out_h},fps={FPS}"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", video,
                    "-t", f"{end - start:.3f}", "-vf", video_filter, "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "18", clip], check=True)


def run_participant(participant, log):
    video = os.path.join(VIDEO_DIR, f"{participant}.mp4")
    out = os.path.join(OUT_DIR, participant)
    os.makedirs(out, exist_ok=True)
    cam = camera_parameters()
    times = window_times(participant)
    order = sorted(times, key=lambda task: times[task][0])

    # 1. one reduced clip per window
    clips = []
    for task in order:
        start, end = max(times[task][0] - MARGIN_S, 0.0), times[task][1] + MARGIN_S
        clip = os.path.join(out, f"{participant}_{task}.mp4")
        cut_clip(video, start, end, clip)
        clips.append((task, start, clip))

    # 2. join the clips
    list_file = os.path.join(out, "concat_list.txt")
    joined = os.path.join(out, f"{participant}_concat.mp4")
    with open(list_file, "w", encoding="utf-8") as f:
        for _, _, clip in clips:
            f.write("file '" + os.path.abspath(clip).replace("\\", "/") + "'\n")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", list_file, "-c", "copy", joined], check=True)

    # 3. OpenFace (AUs, gaze and head pose only)
    exe = os.path.abspath(OPENFACE_EXE)
    subprocess.run([exe, "-f", os.path.abspath(joined), "-out_dir", os.path.abspath(out), "-of", f"{participant}_concat",
                    "-fx", str(cam["fx"]), "-fy", str(cam["fy"]), "-cx", str(cam["cx"]), "-cy", str(cam["cy"]),
                    "-aus", "-gaze", "-pose"], cwd=os.path.dirname(exe), check=True)

    # 4. split the output in per window
    result = pd.read_csv(os.path.join(out, f"{participant}_concat.csv"), skipinitialspace=True)
    first = 0
    for task, start, clip in clips:
        n = n_frames(clip)
        part = result[(result["frame"] > first) & (result["frame"] <= first + n)].copy()
        part.insert(3, "video_time_s", (start + (part["frame"] - first - 1) / FPS).round(4))
        part.to_csv(os.path.join(out, f"{participant}_{task}.csv"), index=False)
        log.writerow({"participant": participant, "task": task, "clip_start_s": round(start, 3),
                      "clip_end_s": round(times[task][1] + MARGIN_S, 3), "win_start_s": round(times[task][0], 3),
                      "win_end_s": round(times[task][1], 3), **{k: round(v, 2) for k, v in cam.items()},
                      "crop_w": CROP, "scale": SCALE, "n_rows": len(part)})
        first += n

    for _, _, clip in clips:
        os.remove(clip)
    os.remove(joined)
    os.remove(list_file)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, "log.csv")
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        log = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new:
            log.writeheader()
        for participant in sys.argv[1:]:
            run_participant(participant, log)
            print(participant, "done")


if __name__ == "__main__":
    main()
