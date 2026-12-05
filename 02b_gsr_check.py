"""
Visual check of every GSR window.
Makes a figure of every GSR window to check visually and reads the filled-in review sheet back in.

Order: 02_gsr_preprocessing.py -> 02b figures -> fill in the sheet -> 02b apply -> 02_gsr_preprocessing.py again
(the cut ranges are bridged before cleaning) -> 03_gsr_features.py
"""

import os
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

OUT_DIR = "data/processed/gsr"
REVIEW_DIR = os.path.join(OUT_DIR, "review")
SHEET = os.path.join(REVIEW_DIR, "review_sheet_GSR.xlsx")

ROW_S = 60.0             # seconds per row
PCT_SPAN = 40.0          # height of a row in % of the window's median level (same in every figure, so can compare the figures next to each other, this makes it easier)
PCT_TICK = 10.0
FA_FLOOR_US = 0.01
FA_PERCENT = 1.9
IGNORE_TOL_S = 0.5
VERDICTS = ["ok", "ok_low_scr", "exclude_parts", "unusable", "unsure"]
USER_COLS = ["verdict", "exclude", "ignore_scr", "note"]


def counted_scrs(scr, t_rel, clean):
    # using the FA see (Methods)
    amp = scr["amplitude_us"].to_numpy(float)
    sc_onset = np.interp(scr["onset_s"].to_numpy(float), t_rel, clean)
    return scr[(amp >= FA_FLOOR_US) & (amp / np.clip(sc_onset, 1e-3, None) >= FA_PERCENT / 100.0)]


def spans(t, mask):
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return [(t[a], t[b - 1]) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def read_ignore():
    path = os.path.join(OUT_DIR, "manual_scr_ignore.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["participant", "task", "peak_s"])
    return pd.read_csv(path)


def draw(w, signal, scr, ignore_times, path):
    t, clean, cut = signal["t_rel"], signal["clean"], signal["cut"].astype(bool)
    bad = spans(t, signal["gap"].astype(bool) | signal["le0"].astype(bool))
    switches = t[1:][np.diff(signal["range"]) != 0]

    scr = counted_scrs(scr, t, clean)
    near = (np.abs(scr["peak_s"].to_numpy()[:, None] - ignore_times[None, :]) <= IGNORE_TOL_S).any(axis=1) \
        if len(ignore_times) and len(scr) else np.zeros(len(scr), dtype=bool)
    ignored, scr = scr[near], scr[~near]

    # y-axis: skin conductance in % of the window's median level, so all figures have the same scale
    median = float(np.median(clean))
    y = 100.0 * clean / median
    start = np.floor(t[0])
    n_rows = int(np.ceil((t[-1] - start) / ROW_S))
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 1.5 + 2.6 * n_rows), squeeze=False)

    for r, ax in enumerate(axes[:, 0]):
        lo, hi = start + r * ROW_S, start + (r + 1) * ROW_S
        m = (t >= lo) & (t <= hi)
        if not m.any():
            ax.set_axis_off()
            continue
        for a, b in bad:
            ax.axvspan(a, b, color="tab:red", alpha=0.2)
        for a, b in spans(t, cut):
            ax.axvspan(a, b, color="0.5", alpha=0.25)
        for x in switches[(switches >= lo) & (switches <= hi)]:
            ax.axvline(x, color="tab:purple", ls=":", lw=0.8)
        ax.plot(t[m], np.where(cut[m], np.nan, y[m]), color="tab:blue", lw=1.3)
        ax.plot(t[m], np.where(cut[m], y[m], np.nan), color="0.4", lw=1.3, ls="--")

        # row height: PCT_SPAN, only larger when the signal does not fit
        needed = (y[m].max() - y[m].min()) * 1.25
        span = max(PCT_SPAN, PCT_TICK * np.ceil(needed / PCT_TICK))
        tick = PCT_TICK if span <= 10 * PCT_SPAN else float(10 ** np.floor(np.log10(span / 4)))
        centre = (y[m].max() + y[m].min()) / 2
        lim = (centre - span / 2, centre + span / 2)
        ax.set_ylim(*lim)
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.grid(axis="y", color="0.9", lw=0.6)
        if span > PCT_SPAN:
            ax.text(0.995, 0.97, f"larger scale in this row: {span:.0f}%", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7, color="tab:red")

        # grey bar: the smallest reaction that counts at this level
        level = float(np.median(clean[m]))
        min_us = max(FA_FLOOR_US, FA_PERCENT / 100.0 * level)
        x_bar, y0 = hi - 0.012 * ROW_S, lim[0] + 0.12 * span
        ax.plot([x_bar, x_bar], [y0, y0 + 100.0 * min_us / median], color="0.45", lw=4, solid_capstyle="butt")
        ax.text(x_bar - 0.4, y0, f"min. reaction\n{min_us:.3f} uS", ha="right", va="bottom", fontsize=7, color="0.35")

        # red dots: SCRs that count, the open circle shows the onset
        for q in scr[(scr["peak_s"] >= lo) & (scr["peak_s"] <= hi)].itertuples():
            y_peak = np.interp(q.peak_s, t, y)
            ax.plot(q.onset_s, np.interp(q.onset_s, t, y), "o", mfc="none", color="tab:red", ms=4)
            ax.plot(q.peak_s, y_peak, "o", color="tab:red", ms=6)
            percent = 100.0 * q.amplitude_us / np.interp(q.onset_s, t, clean)
            ax.text(q.peak_s, y_peak + 0.04 * span, f"{q.amplitude_us:.3f} uS\n{percent:.1f}%",
                    ha="center", fontsize=6.5, color="tab:red")
            ax.text(q.peak_s, lim[0] + 0.01 * span, f"{q.peak_s:.1f}", rotation=90, ha="center", va="bottom",
                    fontsize=6, color="0.35")
        for q in ignored[(ignored["peak_s"] >= lo) & (ignored["peak_s"] <= hi)].itertuples():
            ax.plot(q.peak_s, np.interp(q.peak_s, t, y), "x", color="0.4", ms=8, mew=2)

        ax.set_xlim(lo, hi)
        ax.set_xticks(np.arange(lo, hi + 0.01, 5))
        ax.tick_params(labelsize=7)
        ax.set_ylabel(f"% of level\n{lo:.0f}-{hi:.0f} s", fontsize=8)
        right = ax.secondary_yaxis("right", functions=(lambda v: v * median / 100.0, lambda u: u * 100.0 / median))
        right.set_ylabel("uS", fontsize=7)
        right.tick_params(labelsize=6)

    title = f"{w.participant} {w.task} ({w.device})  |  {len(scr)} SCRs counted  |  SC median {w.sc_median:.2f} uS"
    if w.max_step_us > 10 * max(w.step_p999_us, 1e-4):
        title += f"  |  JUMP of {w.max_step_us:.3f} uS at {w.max_step_at_s:.1f} s"
    axes[0, 0].set_title(title, loc="left", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.003, "blue = skin conductance (% of the median level, right axis uS) | red dot = SCR that counts, "
             "open circle = onset | grey area = cut | red band = gap or SC <= 0 | purple = range switch | x = ignored",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.012, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def make_figures():
    windows = pd.read_csv(os.path.join(OUT_DIR, "windows.csv"))
    windows = windows[windows["status"] == "processed"]
    ignore = read_ignore()
    rows = []
    for w in windows.itertuples():
        signal = np.load(os.path.join(OUT_DIR, "signals", f"{w.participant}_{w.task}.npz"))
        scr = pd.read_csv(os.path.join(OUT_DIR, "scr", f"{w.participant}_{w.task}_scr.csv"))
        times = ignore.loc[(ignore["participant"] == w.participant) & (ignore["task"] == w.task), "peak_s"].to_numpy(float)
        path = os.path.join(REVIEW_DIR, "figures", w.participant, f"{w.participant}_{w.task}.png")
        draw(w, signal, scr, times, path)
        rows.append({"participant": w.participant, "task": w.task, "device": w.device,
                     "sc_median": round(w.sc_median, 3), "max_step_us": round(w.max_step_us, 4),
                     "n_scr": len(counted_scrs(scr, signal["t_rel"], signal["clean"])),
                     "figure": os.path.relpath(path, REVIEW_DIR).replace("\\", "/")})
        print(w.participant, w.task)

    # windows with the largest relative jump first, these are most artefacts ones
    sheet = pd.DataFrame(rows)
    sheet["step_rel"] = sheet["max_step_us"] / sheet["sc_median"].clip(lower=0.05)
    sheet = sheet.sort_values("step_rel", ascending=False)
    for c in USER_COLS:
        sheet[c] = ""
    if os.path.exists(SHEET):  # keep what was already filled in
        old = pd.read_excel(SHEET, dtype=str, keep_default_na=False).set_index(["participant", "task"])
        for c in USER_COLS:
            sheet[c] = [old[c].get((p, t), "") for p, t in zip(sheet["participant"], sheet["task"])]
    sheet.to_excel(SHEET, index=False)
    print(f"review sheet -> {SHEET}")


def parse_ranges(text, where):
    ranges = []
    for part in [x.strip() for x in str(text).replace(",", ".").split(";") if x.strip()]:
        m = re.fullmatch(r"(start|\d+(?:\.\d+)?)\s*-\s*(end|\d+(?:\.\d+)?)", part.lower())
        if not m:
            sys.exit(f"{where}: cannot read '{part}', write e.g. 68.9-70.6")
        a = 0.0 if m.group(1) == "start" else float(m.group(1))
        b = 1e6 if m.group(2) == "end" else float(m.group(2))
        ranges.append((a, b))
    return ranges


def parse_ignore(text, where, participant, task):
    times = []
    for part in [x.strip() for x in str(text).replace(",", ".").split(";") if x.strip()]:
        x = float(part)
        scr = pd.read_csv(os.path.join(OUT_DIR, "scr", f"{participant}_{task}_scr.csv"))
        scr = scr[scr["amplitude_us"] >= FA_FLOOR_US]
        distance = (scr["peak_s"] - x).abs()
        if distance.min() > IGNORE_TOL_S:
            sys.exit(f"{where}: no SCR near {x} s")
        times.append(float(scr["peak_s"].loc[distance.idxmin()]))
    return times


def apply_sheet():
    sheet = pd.read_excel(SHEET, dtype=str, keep_default_na=False)
    cuts, ignore, review = [], [], []
    for r in sheet.itertuples():
        where = f"{r.participant} {r.task}"
        verdict = r.verdict.strip().lower()
        if verdict and verdict not in VERDICTS:
            sys.exit(f"{where}: unknown verdict '{r.verdict}'")
        ranges = parse_ranges(r.exclude, where)
        if verdict == "unusable":
            ranges = [(0.0, 1e6)]
        note = r.note.strip()
        for a, b in ranges:
            cuts.append({"participant": r.participant, "task": r.task, "start_s": a, "end_s": b, "note": note})
        for x in parse_ignore(r.ignore_scr, where, r.participant, r.task):
            ignore.append({"participant": r.participant, "task": r.task, "peak_s": x, "note": note})
        if verdict:
            review.append({"participant": r.participant, "task": r.task, "verdict": verdict, "note": note})

    pd.DataFrame(cuts, columns=["participant", "task", "start_s", "end_s", "note"]).to_csv(
        os.path.join(OUT_DIR, "manual_exclusions.csv"), index=False)
    pd.DataFrame(ignore, columns=["participant", "task", "peak_s", "note"]).to_csv(
        os.path.join(OUT_DIR, "manual_scr_ignore.csv"), index=False)
    pd.DataFrame(review, columns=["participant", "task", "verdict", "note"]).to_csv(
        os.path.join(OUT_DIR, "manual_window_review.csv"), index=False)
    print(f"{len(review)} windows checked, {len(cuts)} cut ranges, {len(ignore)} ignored SCRs")


if __name__ == "__main__":
    if sys.argv[1:] == ["figures"]:
        make_figures()
    elif sys.argv[1:] == ["apply"]:
        apply_sheet()
    else:
        print(__doc__)
