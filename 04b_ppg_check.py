"""
PPG check
Makes figures for every window for the visual check and reads the filled-in review sheet back in.

Order: 04_ppg_preprocessing.py -> 04b figures -> fill in the sheet -> 04b apply -> 05_ppg_features.py
"""

import os
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = "data/processed/ppg"
REVIEW_DIR = os.path.join(OUT_DIR, "review")
SHEET = os.path.join(REVIEW_DIR, "review_sheet_PPG.xlsx")

QUALITY_MARK = 0.86      # only used to colour intervals with an unusual pulse shape
GROUP_GAP_S = 3.0        # events closer than this, zoom panel
PAD_S = 2.5
MAX_PANELS = 12
ROW_S = 30.0             # seconds per row in the figure
SNAP_S = 0.06            # a typed peak time must be this close to a real peak, when misclick
VERDICTS = ["ok", "exclude_parts", "unusable", "unsure"]
USER_COLS = ["verdict", "exclude", "wrong_inserted", "note"]
COLORS = {"inserted": "tab:green", "removed": "tab:purple", "kubios": "tab:red", "range": "tab:orange", "quality": "0.45"}


def band_colour(q):
    if not q.in_range:
        return COLORS["range"]
    if q.kubios_flag:
        return COLORS["kubios"]
    if q.q_min < QUALITY_MARK:
        return COLORS["quality"]
    return None


def peak_labels(ax, times, bottom, colour):
    for t in times:
        ax.text(t, bottom, f"{t:.2f}", rotation=90, ha="center", va="top", fontsize=6, color=colour)


def draw_peaks(ax, s, lo, hi, bottom):
    t, clean = s["t_rel"], s["clean"]
    real = s["peaks"][~np.isin(s["peaks"], s["inserted"])]
    real = real[(real >= lo) & (real <= hi)]
    removed = s["removed"][(s["removed"] >= lo) & (s["removed"] <= hi)]
    inserted = s["inserted"][(s["inserted"] >= lo) & (s["inserted"] <= hi)]
    ax.plot(real, np.interp(real, t, clean), "ko", ms=3.5)
    ax.plot(removed, np.interp(removed, t, clean), "x", color=COLORS["removed"], ms=9, mew=2)
    for x in inserted:
        ax.axvline(x, color=COLORS["inserted"], ls="--", lw=1.6)
    peak_labels(ax, real, bottom, "k")
    peak_labels(ax, removed, bottom, COLORS["removed"])
    peak_labels(ax, inserted, bottom, COLORS["inserted"])


def draw_intervals(ax, rr, lo, hi, top):
    for q in rr[(rr["t_end_s"] > lo) & (rr["t_start_s"] < hi)].itertuples():
        colour = band_colour(q)
        if colour:
            ax.axvspan(q.t_start_s, q.t_end_s, color=colour, alpha=0.15)
        mid = (q.t_start_s + q.t_end_s) / 2
        if lo <= mid <= hi:
            ax.text(mid, top, f"{q.rr_ms:.0f}", ha="center", fontsize=6.5,
                    color=COLORS["inserted"] if q.inserted else "0.35")


# Figure 1: zoom panels on the events
def events(rr, s):
    found = [(t, t, "inserted") for t in s["inserted"]] + [(t, t, "removed") for t in s["removed"]]
    for q in rr.itertuples():
        if not q.in_range:
            found.append((q.t_start_s, q.t_end_s, "range"))
        elif q.kubios_flag:
            found.append((q.t_start_s, q.t_end_s, "kubios"))
        elif q.q_min < QUALITY_MARK:
            found.append((q.t_start_s, q.t_end_s, "quality"))
    found.sort()
    groups = []
    for e in found:
        if groups and e[0] - groups[-1][-1][1] < GROUP_GAP_S:
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def draw_events(w, rr, s, path):
    groups = events(rr, s)
    order = ["range", "inserted", "removed", "kubios", "quality"]
    rank = [min(order.index(e[2]) for e in g) for g in groups]
    shown = [groups[i] for i in sorted(np.argsort(rank, kind="stable")[:MAX_PANELS])]

    n_rows = 1 + int(np.ceil(len(shown) / 2))
    fig = plt.figure(figsize=(15, 3.4 * n_rows))
    grid = fig.add_gridspec(n_rows, 2)

    # top: the RR series of the whole window
    ax = fig.add_subplot(grid[0, :])
    ax.plot(s["raw_rr_t"], s["raw_rr_ms"], color="0.7", lw=0.8, label="detected peaks")
    ax.plot(rr["t_start_s"], rr["rr_ms"], color="tab:green", lw=0.9, label="after correction")
    k = rr["kubios_flag"] & rr["in_range"]
    ax.scatter(rr["t_start_s"][k], rr["rr_ms"][k], s=12, color=COLORS["kubios"], zorder=3, label="Kubios flag")
    o = ~rr["in_range"]
    ax.scatter(rr["t_start_s"][o], rr["rr_ms"][o].clip(275, 2200), s=20, marker="x", color=COLORS["range"], zorder=3,
               label="outside 375-2000 ms")
    ax.set_ylabel("RR (ms)")
    ax.legend(fontsize=7, loc="upper right", ncol=4)
    ax.set_title(f"{w.participant} {w.task} ({w.device}) | {len(groups)} events: {len(s['inserted'])} inserted, "
                 f"{len(s['removed'])} removed, {int(k.sum())} Kubios-flagged, {int(o.sum())} out of range",
                 loc="left", fontsize=9)

    # zoom panels
    t, clean = s["t_rel"], s["clean"]
    for i, g in enumerate(shown):
        ax = fig.add_subplot(grid[1 + i // 2, i % 2])
        lo, hi = g[0][0] - PAD_S, max(e[1] for e in g) + PAD_S
        m = (t >= lo) & (t <= hi)
        top, bottom = clean[m].max(), clean[m].min()
        span = top - bottom
        ax.plot(t[m], clean[m], lw=0.9, color="tab:blue")
        draw_intervals(ax, rr, lo, hi, top + 0.12 * span)
        draw_peaks(ax, s, lo, hi, bottom - 0.08 * span)
        ax.set_ylim(bottom - 0.55 * span, top + 0.3 * span)
        kinds = sorted({e[2] for e in g}, key=order.index)
        ax.set_title(f"{lo:.1f}-{hi:.1f} s | " + ", ".join(kinds), loc="left", fontsize=8)
        ax.tick_params(labelsize=7)

    fig.text(0.01, 0.002, "black dot = peak used | green dashed = inserted peak | purple x = removed peak | red band = Kubios "
             "flag | orange band = outside 375-2000 ms | grey band = pulse quality < 0.86 | numbers above = RR (ms) | "
             "numbers below = peak time (s)", fontsize=7)
    fig.tight_layout(rect=(0, 0.012, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return len(groups)


# Figure 2: the whole window overview

def draw_full(w, rr, s, path):
    t, clean = s["t_rel"], s["clean"]
    start = np.floor(t[0])
    n_rows = int(np.ceil((t[-1] - start) / ROW_S))
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 2.3 * n_rows + 0.6), squeeze=False)
    for r, ax in enumerate(axes[:, 0]):
        lo, hi = start + r * ROW_S, start + (r + 1) * ROW_S
        m = (t >= lo) & (t <= hi)
        if not m.any():
            ax.set_axis_off()
            continue
        top, bottom = clean[m].max(), clean[m].min()
        span = top - bottom if top > bottom else 1.0
        draw_intervals(ax, rr, lo, hi, top + 0.1 * span)
        ax.plot(t[m], clean[m], lw=0.8, color="tab:blue")
        draw_peaks(ax, s, lo, hi, bottom - 0.08 * span)
        ax.set_xlim(lo, hi)
        ax.set_ylim(bottom - 0.6 * span, top + 0.3 * span)
        ax.set_yticks([])
        ax.set_xticks(np.arange(lo, hi + 0.01, 2))
        ax.tick_params(labelsize=7)
        ax.set_ylabel(f"{lo:.0f}-{hi:.0f} s", fontsize=8)
    axes[0, 0].set_title(f"{w.participant} {w.task} ({w.device}) | whole window, {ROW_S:.0f} s per row", loc="left", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def make_figures():
    windows = pd.read_csv(os.path.join(OUT_DIR, "windows.csv"))
    rows = []
    for w in windows[windows["status"] == "processed"].itertuples():
        rr = pd.read_csv(os.path.join(OUT_DIR, "rr", f"{w.participant}_{w.task}.csv"))
        s = np.load(os.path.join(OUT_DIR, "signals", f"{w.participant}_{w.task}.npz"))
        figure = os.path.join("figures", w.participant, f"{w.participant}_{w.task}.png")
        full = os.path.join("full", w.participant, f"{w.participant}_{w.task}_full.png")
        n_events = draw_events(w, rr, s, os.path.join(REVIEW_DIR, figure))
        draw_full(w, rr, s, os.path.join(REVIEW_DIR, full))
        rows.append({"participant": w.participant, "task": w.task, "device": w.device, "n_events": n_events,
                     "n_inserted": len(s["inserted"]), "n_removed": len(s["removed"]),
                     "n_out_of_range": int((~rr["in_range"]).sum()),
                     "figure": figure.replace("\\", "/"), "full_figure": full.replace("\\", "/")})
        print(w.participant, w.task)

    sheet = pd.DataFrame(rows)
    for c in USER_COLS:
        sheet[c] = ""
    if os.path.exists(SHEET):  # keep what was already filled in
        old = pd.read_excel(SHEET, dtype=str, keep_default_na=False).set_index(["participant", "task"])
        for c in USER_COLS:
            sheet[c] = [old[c].get((p, t), "") for p, t in zip(sheet["participant"], sheet["task"])]
    sheet.to_excel(SHEET, index=False)
    print(f"review sheet -> {SHEET}")


# Reading the filled-in sheet

def peak_times(participant, task):
    rr = pd.read_csv(os.path.join(OUT_DIR, "rr", f"{participant}_{task}.csv"))
    return np.r_[rr["t_start_s"].to_numpy(), rr["t_end_s"].to_numpy()[-1:]], rr


def snap(x, peaks, where):
    if x == "start":
        return 0.0
    if x == "end":
        return 1e6
    i = int(np.argmin(np.abs(peaks - x)))
    if abs(peaks[i] - x) > SNAP_S:
        sys.exit(f"{where}: {x:.2f} is not a peak time")
    return float(peaks[i])


def parse_ranges(text, where, peaks):
    ranges = []
    for part in [x.strip() for x in str(text).replace(",", ".").split(";") if x.strip()]:
        m = re.fullmatch(r"(start|\d+(?:\.\d+)?)\s*-\s*(end|\d+(?:\.\d+)?)", part.lower())
        if not m:
            sys.exit(f"{where}: cannot read '{part}', write e.g. 130.25-135.77")
        a, b = (g if g in ("start", "end") else float(g) for g in m.groups())
        ranges.append((snap(a, peaks, where), snap(b, peaks, where)))
    return ranges


def wrong_peak_ranges(text, where, peaks, rr):
    # cut from the real peak before the wrong peak to the real peak after it, when one peak is wrong, both RR are wrong.
    inserted = rr["inserted"].to_numpy(bool)
    is_inserted = np.r_[False, inserted[1:] & inserted[:-1], False]
    ranges = []
    for part in [x.strip() for x in str(text).replace(",", ".").split(";") if x.strip()]:
        x = float(part)
        i = int(np.argmin(np.abs(peaks - x)))
        if abs(peaks[i] - x) > SNAP_S:
            sys.exit(f"{where}: wrong_inserted {x:.2f} is not a peak time")
        j, k = max(i - 1, 0), min(i + 1, len(peaks) - 1)
        while j > 0 and is_inserted[j]:
            j -= 1
        while k < len(peaks) - 1 and is_inserted[k]:
            k += 1
        ranges.append((float(peaks[j]), float(peaks[k])))
    return ranges


def apply_sheet():
    sheet = pd.read_excel(SHEET, dtype=str, keep_default_na=False)
    cuts, review = [], []
    for r in sheet.itertuples():
        where = f"{r.participant} {r.task}"
        verdict = r.verdict.strip().lower()
        if verdict and verdict not in VERDICTS:
            sys.exit(f"{where}: unknown verdict '{r.verdict}'")
        peaks, rr = peak_times(r.participant, r.task)
        ranges = parse_ranges(r.exclude, where, peaks) + wrong_peak_ranges(r.wrong_inserted, where, peaks, rr)
        if verdict == "unusable":
            ranges = [(0.0, 1e6)]
        note = r.note.strip()
        for a, b in ranges:
            cuts.append({"participant": r.participant, "task": r.task, "start_s": a, "end_s": b, "note": note})
        if verdict:
            review.append({"participant": r.participant, "task": r.task, "verdict": verdict, "note": note})

    pd.DataFrame(cuts, columns=["participant", "task", "start_s", "end_s", "note"]).to_csv(
        os.path.join(OUT_DIR, "manual_exclusions.csv"), index=False)
    pd.DataFrame(review, columns=["participant", "task", "verdict", "note"]).to_csv(
        os.path.join(OUT_DIR, "manual_window_review.csv"), index=False)
    print(f"{len(review)} windows checked, {len(cuts)} cut ranges")


if __name__ == "__main__":
    if sys.argv[1:] == ["figures"]:
        make_figures()
    elif sys.argv[1:] == ["apply"]:
        apply_sheet()
    else:
        print(__doc__)
