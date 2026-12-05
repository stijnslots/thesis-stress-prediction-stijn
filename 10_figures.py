"""
10 Figures
Draws the figures of the thesis (Figures 1 to 7 and A1, A2 of the thesis).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import MaxNLocator

FEATURES_DIR = "data/processed/features"
RESULTS_DIR = "results/modelling"
OUT_DIR = "results/figures"

plt.rcParams.update({"font.family": "Arial", "font.size": 10}) #same as in the thesis
BLUE = "#4C72B0"
TASKS = ["stroop", "arithmetic", "face_recall"]
TASK_NAME = {"stroop": "Numerical Stroop task", "arithmetic": "Mental Arithmetic task",
             "face_recall": "Face Memory Recognition task"}
TASK_COLOR = {"stroop": "#4C72B0", "arithmetic": "#DD8452", "face_recall": "#55A868"}
CM = 1 / 2.54

# feature names (Figure 7)
FEATURE_NAME = {"gsr_scl_mean": "Mean SC", "gsr_scr_per_min": "SCR rate", "gsr_scr_amp_mean": "Mean SCR amplitude",
                "gsr_scr_rise_mean": "Mean SCR rise time", "gsr_scl_sd": "SD of SC",
                "gsr_scr_amp_sum_per_min": "Summed SCR amplitude", "gsr_scl_slope": "Slope of SC",
                "ppg_mean_rr": "Mean IBI", "ppg_ln_rmssd": "ln RMSSD", "ppg_sdnn": "SDNN", "ppg_pnn50": "pNN50",
                "ppg_ln_hf": "ln HF", "ppg_lf": "LF", "ppg_lf_hf": "LF/HF ratio", "video_blink_per_min": "Blink rate",
                "video_head_motion": "Head motion", "video_head_rx_sd": "SD head rotation x",
                "video_head_ry_sd": "SD head rotation y", "video_head_rz_sd": "SD head rotation z"}


def label(feature):
    feature = feature.removesuffix("_bc")
    if feature in FEATURE_NAME:
        return FEATURE_NAME[feature]
    au = feature.split("_")[1][2:]
    if feature.endswith("_r"):
        kind = "intensity"
    else:
        kind = "presence"
    return f"AU{au} {kind}"


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Figure 1: analysis pipeline

def figure1():
    colours = {"input": ("#6B6B6B", "#F1F1F1"), "prep": ("#2E6DB4", "#E3EEF9"), "gsr": ("#2A9D8F", "#E2F3F1"),
               "ppg": ("#E07B20", "#FDEEDD"), "video": ("#5B5EA6", "#E9E9F5"), "split": ("#D4A017", "#FDF6DC"),
               "model": ("#7B3F9E", "#F2E8F7"), "eval": ("#3E9A4E", "#E5F3E7"), "rq3": ("#B5345C", "#FBE6EE")}
    width, height = 10.6, 14.8
    sub_size = 8.6
    arrow_colour = "#4A4A4A"
    fig, ax = plt.subplots(figsize=(width * 0.8, height * 0.8))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def box(x, y, w, h, kind, title, sub=None, title_size=11, title_pos=0.33, sub_pos=0.70):
        edge, fill = colours[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", linewidth=1.5,
                                    edgecolor=edge, facecolor=fill, zorder=2))
        if sub:
            ax.text(x + w / 2, y + h * title_pos, title, ha="center", va="center", fontsize=title_size,
                    fontweight="bold", zorder=3)
            ax.text(x + w / 2, y + h * sub_pos, sub, ha="center", va="center", fontsize=sub_size, zorder=3,
                    linespacing=1.4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold",
                    zorder=3, linespacing=1.2)

    def arrow(x0, y0, x1, y1, dashed=False):
        if dashed:
            style = (0, (4, 3))
        else:
            style = "-"
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, linewidth=1.3,
                                     color=arrow_colour, linestyle=style, zorder=1, shrinkA=0, shrinkB=0))

    left, right = 0.3, 8.5
    main_w = right - left

    # inputs
    input_w = 1.8
    input_gap = (main_w - 4 * input_w) / 3
    for i, title in enumerate(["GSR", "PPG", "Video", "Stress\nratings 0–9"]):
        x = left + i * (input_w + input_gap)
        box(x, 0.3, input_w, 0.85, "input", title, title_size=10)
        arrow(x + input_w / 2, 1.15, x + input_w / 2, 1.55)
    pss_x, pss_w = 8.85, 1.45
    box(pss_x, 0.3, pss_w, 0.85, "input", "PSS-10", title_size=10)

    # synchronisation and windows
    box(left, 1.55, main_w, 0.95, "prep", "Synchronisation", "GSR, PPG and video matched in time")
    arrow(left + main_w / 2, 2.5, left + main_w / 2, 2.85)
    box(left, 2.85, main_w, 0.95, "prep", "Task windows", "One baseline window and three task windows per participant")

    # features
    feature_w = 2.5
    feature_gap = (main_w - 3 * feature_w) / 2
    for i, (kind, title) in enumerate([("gsr", "GSR features"), ("ppg", "PPG features"), ("video", "Video features")]):
        x = left + i * (feature_w + feature_gap)
        arrow(x + feature_w / 2, 3.8, x + feature_w / 2, 4.2)
        box(x, 4.2, feature_w, 0.7, kind, title, title_size=10.5)
        arrow(x + feature_w / 2, 4.9, x + feature_w / 2, 5.3)
    box(left, 5.3, main_w, 0.95, "prep", "Baseline correction", "Task value − baseline value")
    arrow(left + main_w / 2, 6.25, left + main_w / 2, 6.6)
    box(left, 6.6, main_w, 0.95, "split", "Split by participant", "80% development set  │  20% hold-out set")

    # nested CV
    cv_x, cv_y, cv_w, cv_h = left, 8.0, main_w, 3.4
    edge = colours["model"][0]
    ax.add_patch(FancyBboxPatch((cv_x, cv_y), cv_w, cv_h, boxstyle="round,pad=0,rounding_size=0.12", linewidth=1.5,
                                linestyle=(0, (4, 3)), edgecolor=edge, facecolor="white", zorder=1.5))
    ax.text(cv_x + cv_w / 2, cv_y + 0.32, "Repeated nested participant-grouped 10-fold CV", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=edge, zorder=3)
    arrow(cv_x + cv_w / 2, 7.55, cv_x + cv_w / 2, cv_y)
    model_w = 3.7
    box(cv_x + 0.2, cv_y + 0.6, model_w, 1.15, "model", "Unimodal (RQ1)", "GSR  ·  PPG\nVideo", title_size=10.5)
    box(cv_x + cv_w - 0.2 - model_w, cv_y + 0.6, model_w, 1.15, "model", "Fusion (RQ2)",
        "GSR+PPG  ·  GSR+Video  ·  PPG+Video\nGSR+PPG+Video", title_size=10.5)
    lines = [(2.1, "Regression (0–9):", "bold"),
             (2.38, "RF, XGBoost, SVR  vs.  linear regression and the median rating", "normal"),
             (2.75, "Classification (three classes):", "bold"),
             (3.03, "RF, XGBoost, SVC  vs.  logistic regression and chance level", "normal")]
    for dy, text, weight in lines:
        ax.text(cv_x + 0.3, cv_y + dy, text, ha="left", va="center", fontsize=sub_size, fontweight=weight, zorder=3)

    # evaluation, importance and RQ3
    arrow(cv_x + cv_w / 2, cv_y + cv_h, cv_x + cv_w / 2, 11.85)
    box(left, 11.85, main_w, 1.1, "eval", "Evaluation", "Selected models tested once on the hold-out set",
        title_pos=0.30, sub_pos=0.68)
    bottom_w = 3.8
    arrow(left + bottom_w / 2, 12.95, left + bottom_w / 2, 13.35)
    box(left, 13.35, bottom_w, 1.1, "eval", "Feature importance", "Permutation importance")
    arrow(right - bottom_w / 2, 12.95, right - bottom_w / 2, 13.35)
    box(right - bottom_w, 13.35, bottom_w, 1.1, "rq3", "Error analysis (RQ3)",
        "Prediction error vs. PSS-10,\nby task and by gender", title_pos=0.27, sub_pos=0.68)

    # PSS-10 line to the error analysis
    pss_mid = pss_x + pss_w / 2
    ax.plot([pss_mid, pss_mid], [1.15, 13.8], color=arrow_colour, linewidth=1.3, linestyle=(0, (4, 3)), zorder=1)
    arrow(pss_mid, 13.8, right, 13.8, dashed=True)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(OUT_DIR, f"figure1_pipeline.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# Figure 2: session procedure

def figure2():
    phases = {"Preparation": ("#6B6B6B", "#F1F1F1"), "Resting phase": ("#2E6DB4", "#E3EEF9"),
              "Experimental phase": ("#E07B20", "#FDEEDD"), "End": ("#3E9A4E", "#E5F3E7")}
    block_w, block_h, block_y = 1.55, 1.7, 2.05
    gap, phase_gap = 0.42, 0.55
    blocks = [   # (label, phase, analysed)
        ("Background\nquestionnaire\n& informed\nconsent", "Preparation", False),
        ("Sensor\nfitting", "Preparation", False),
        ("Normal\nbreathing\n(3 min)", "Resting phase", True),
        ("Paced\nbreathing\n(3 min)", "Resting phase", False),
        ("Numerical\nStroop\ntask", "Experimental phase", True),
        ("Face\nMemory\nEncoding\ntask", "Experimental phase", False),
        ("Mental\nArithmetic\ntask", "Experimental phase", True),
        ("Face\nMemory\nRecognition\ntask", "Experimental phase", True),
        ("Debriefing", "End", False),
    ]

    # x position of every block, gap between two phases is larger
    xs, x = [], 0.25
    for i, (_, phase, _) in enumerate(blocks):
        if i > 0:
            if blocks[i - 1][1] == phase:
                x += block_w + gap
            else:
                x += block_w + phase_gap
        xs.append(x)
    width = xs[-1] + block_w + 0.25
    fig, ax = plt.subplots(figsize=(width * 0.82, 4.75 * 0.82))
    ax.set_xlim(0, width)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    for phase, (edge, fill) in phases.items():
        in_phase = [i for i, block in enumerate(blocks) if block[1] == phase]
        x0, x1 = xs[in_phase[0]] - 0.18, xs[in_phase[-1]] + block_w + 0.18
        ax.add_patch(FancyBboxPatch((x0, 0.15), x1 - x0, 4.5, boxstyle="round,pad=0,rounding_size=0.18", linewidth=1.4,
                                    linestyle=(0, (4, 3)), edgecolor=edge, facecolor=fill, zorder=0))
        ax.text((x0 + x1) / 2, 4.3, phase, ha="center", va="center", fontsize=12, fontweight="bold", color=edge)
    for (text, phase, analysed), x in zip(blocks, xs):
        # analysed blocks get a bold border and text
        if analysed:
            line, weight = 3.0, "bold"
        else:
            line, weight = 1.0, "normal"
        ax.add_patch(FancyBboxPatch((x, block_y), block_w, block_h, boxstyle="round,pad=0,rounding_size=0.1",
                                    linewidth=line, edgecolor=phases[phase][0], facecolor="white", zorder=2))
        ax.text(x + block_w / 2, block_y + block_h / 2, text, ha="center", va="center", fontsize=9.5,
                fontweight=weight, color="#1A1A1A", linespacing=1.25, zorder=3)

    def arrow(p0, p1):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color="#404040",
                                     shrinkA=0, shrinkB=0, zorder=4))

    middle = block_y + block_h / 2
    for i in range(len(blocks) - 1):
        arrow((xs[i] + block_w, middle), (xs[i + 1], middle))

    # stress rating after every task
    rating_w, rating_h, rating_y = 1.6, 0.7, 0.42
    for i, (_, phase, _) in enumerate(blocks):
        if phase != "Experimental phase":
            continue
        x_mid = (xs[i] + block_w + xs[i + 1]) / 2
        if blocks[i + 1][1] != "Experimental phase":   # no break after the last task
            w, text = 1.25, "Stress rating"
        else:
            w, text = rating_w, "Stress rating\n+ 2-min break"
        ax.add_patch(FancyBboxPatch((x_mid - w / 2, rating_y), w, rating_h, boxstyle="round,pad=0,rounding_size=0.06",
                                    linewidth=0.9, edgecolor="#8C8C8C", facecolor="#EBEBEB", zorder=2))
        ax.text(x_mid, rating_y + rating_h / 2, text, ha="center", va="center", fontsize=8.2, color="#1A1A1A",
                linespacing=1.2, zorder=3)
        arrow((x_mid, rating_y + rating_h), (x_mid, middle))
    save(fig, "figure2_procedure")


# Figures 3 and 4: stress ratings and PSS-10

def figure3(final):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, task in zip(axes, TASKS):
        ratings = final.loc[final["task"] == task, "rating"]
        counts = [(ratings == k).sum() for k in range(10)]
        ax.bar(range(10), counts, color=BLUE)
        ax.set_xticks(range(10))
        ax.set_title(TASK_NAME[task])
        ax.set_xlabel("Stress rating")
    axes[0].set_yticks(range(0, 20, 2))
    axes[0].set_ylabel("Number of participants")
    fig.tight_layout()
    save(fig, "figure3_ratings_per_task")


def figure4(final, questionnaire):
    scores = questionnaire.loc[questionnaire["participant"].isin(final["participant"]), "pss10"]
    counts = np.histogram(scores, bins=np.arange(0, 42, 2))[0]
    fig, ax = plt.subplots(figsize=(12 * CM, 7.5 * CM))
    ax.bar(np.arange(1, 41, 2), counts, width=1.6, color=BLUE)
    ax.axvline(scores.mean(), color="black", linestyle="--", linewidth=1)
    ax.set_ylim(0, counts.max() + 1.5)
    ax.text(scores.mean() + 0.6, counts.max() + 1.4, f"M = {scores.mean():.1f}", va="top", ha="left", fontsize=9)
    ax.set_xlim(0, 40)
    ax.set_xticks(range(0, 41, 4))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("PSS-10 total score")
    ax.set_ylabel("Number of participants")
    fig.tight_layout()
    save(fig, "figure4_pss10")


# Figures 5 to 7: hold-out results

def figure5():
    table = pd.read_csv(os.path.join(RESULTS_DIR, "holdout_regression.csv"))
    y_pos = np.arange(len(table))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    panels = [("baseline", "Selected model minus LR"), ("median", "Selected model minus median rating")]
    for ax, (reference, title) in zip(axes, panels):
        d = table[f"d_selected_{reference}"].to_numpy()
        low = table[f"d_selected_{reference}_low"].to_numpy()
        high = table[f"d_selected_{reference}_high"].to_numpy()
        ax.errorbar(d, y_pos, xerr=[d - low, high - d], fmt="s", color=BLUE, ecolor=BLUE, capsize=2.5, markersize=5)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.axhline(3.5, color="0.8", linewidth=0.8)   # unimodal (RQ1) above, multi modal (RQ2) below
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Difference in MAE (negative favours the model)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(table["feature_set"])
    fig.tight_layout()
    save(fig, "figure5_forest_holdout")


def figure6(windows):
    holdout = windows[windows["set"] == "holdout"]
    offset = {"stroop": -0.15, "arithmetic": 0.0, "face_recall": 0.15}   # there is a small shift so the tasks do not overlap each other
    fig, ax = plt.subplots(figsize=(5.0, 4.9))
    for task in TASKS:
        part = holdout[holdout["task"] == task]
        ax.scatter(part["y"] + offset[task], part["pred"], s=22, color=TASK_COLOR[task], alpha=0.85, label=TASK_NAME[task],
                   edgecolor="none")
    ax.plot([0, 9], [0, 9], "k--", linewidth=1, label="Perfect prediction")
    ax.axhline(3, color="0.55", linestyle=":", linewidth=1.2, label="Constant median rating (3)")
    slope, intercept = np.polyfit(holdout["y"], holdout["pred"], 1)
    ax.plot([0, 9], [intercept, intercept + 9 * slope], color="0.35", linewidth=1.8,
            label=f"Least-squares line (slope {slope:.2f})")
    ax.set_xlim(-0.6, 9.6)
    ax.set_ylim(-0.6, 9.6)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Reported rating")
    ax.set_ylabel("Predicted rating")
    ax.set_title(f"Hold-out set ({holdout['participant'].nunique()} participants, {len(holdout)} windows)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, "figure6_pred_vs_reported_holdout")


def figure7():
    colour = {"gsr": "#0072B2", "ppg": "#E69F00", "video": "#009E73"}
    importance = pd.read_csv(os.path.join(RESULTS_DIR, "importance_regression_holdout.csv"))
    importance = importance[(importance["feature_set"] == "GSR+PPG+Video") & importance["feature"].str.endswith("_bc")]
    top = importance.sort_values("mean", ascending=False).head(15).iloc[::-1]   # most important features, starting with the largest
    names, colours = [], []
    for feature in top["feature"]:
        names.append(label(feature))
        colours.append(colour[feature.split("_")[0]])
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.barh(names, top["mean"], xerr=top["sd"], color=colours, ecolor="#555555",
            error_kw={"lw": 0.8, "capsize": 2}, height=0.7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Increase in MAE after shuffling the feature (hold-out set)", fontsize=9)
    ax.tick_params(axis="both", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = [Patch(color=colour["gsr"], label="GSR"), Patch(color=colour["ppg"], label="PPG"),
              Patch(color=colour["video"], label="Video")]
    ax.legend(handles=legend, loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "figure7_importance_holdout")


# Figures A1 and A2

def figure_a1(windows):
    names = {"stroop": "Numerical\nStroop task", "arithmetic": "Mental\nArithmetic task",
             "face_recall": "Face Memory\nRecognition task"}
    rng = np.random.default_rng(1)   # small random shift to the left or right, so points with the same error do not overlap
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=True)
    panels = [("development", "Development set (out-of-fold)"), ("holdout", "Hold-out set")]
    for ax, (set_name, title) in zip(axes, panels):
        errors = []
        for task in TASKS:
            errors.append(windows[(windows["set"] == set_name) & (windows["task"] == task)]["abs_error"].to_numpy())
        ax.boxplot(errors, widths=0.5, showfliers=False, medianprops={"color": "black"})
        for i, e in enumerate(errors):
            ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(e)), e, s=12, color=BLUE, alpha=0.7, edgecolor="none")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([names[task] for task in TASKS])
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Absolute error (rating points)")
    fig.tight_layout()
    save(fig, "figureA1_error_by_task")


def figure_a2():
    classes = ["low (0–2)", "medium (3–5)", "high (6–9)"]
    fig, axes = plt.subplots(2, 1, figsize=(4.4, 7.8))
    panels = [("development", "Development set (n = 46)"), ("holdout", "Hold-out set (n = 12)")]   # participants per set
    for ax, (set_name, title) in zip(axes, panels):
        counts = pd.read_csv(os.path.join(RESULTS_DIR, f"confusion_{set_name}.csv"), index_col=0).to_numpy()
        share = counts / counts.sum(axis=1, keepdims=True)   # share of each reported class
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                # everything is in APA style, so there is no leading zero
                if share[i, j] < 1:
                    text = f"{share[i, j]:.2f}".lstrip("0")
                else:
                    text = "1.00"
                if share[i, j] > 0.6:
                    colour = "white"
                else:
                    colour = "black"
                ax.text(j, i, f"{text}\n({counts[i, j]})", ha="center", va="center", fontsize=9, color=colour)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(classes, fontsize=8.5)
        ax.set_yticklabels(classes, fontsize=8.5)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Reported class")
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    save(fig, "figureA2_confusion")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    final = pd.read_csv(os.path.join(FEATURES_DIR, "final_sample.csv"))
    questionnaire = pd.read_csv(os.path.join(FEATURES_DIR, "questionnaire.csv"))
    windows = pd.read_csv(os.path.join(RESULTS_DIR, "window_errors.csv"))
    figure1()
    figure2()
    figure3(final)
    figure4(final, questionnaire)
    figure5()
    figure6(windows)
    figure7()
    figure_a1(windows)
    figure_a2()


if __name__ == "__main__":
    main()
