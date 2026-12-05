"""
09 Modelling
Predicts the stress rating with regression (0-9) and classification (low 0-2, medium 3-5, high 6-9), compares the models and runs the error analysis and permutation importance.
"""

import glob
import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, rankdata, spearmanr, uniform
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

FEATURE_FILE = "data/processed/features/final_sample.csv"
QUESTIONNAIRE_FILE = "data/processed/features/questionnaire.csv"
OUT_DIR = "results/modelling"

SEED = 1                 # every random step, the outer folds of repeat r use SEED + r (so later 2-11)
HOLDOUT = 0.20           # share of the participants in the hold-out set (split is based on participants, not tasks)
N_REPEATS = 10           # repeats of the outer CV
N_OUTER = 10             # outer folds
N_INNER = 5              # inner folds (tuning)
N_ITER = 50              # random-search candidates
N_BOOT = 1000            # bootstrap resamples over participants
N_PERM_CV = 20           # permutations per feature in every CV test fold
N_PERM_HOLDOUT = 100     # permutations per feature on the hold-out set
RF_TREES = 500
CORR_THRESHOLD = 0.9     # of a pair with Spearman above this, the feature with the lower priority is removed (see Thesis)
CLASS_EDGES = [-0.5, 2.5, 5.5, 9.5]
TASKS = ["stroop", "arithmetic", "face_recall"]

MODALITIES = ["gsr", "ppg", "video"]
FEATURE_SETS = {"GSR": ["gsr"], "PPG": ["ppg"], "Video": ["video"], "GSR+PPG": ["gsr", "ppg"],
                "GSR+Video": ["gsr", "video"], "PPG+Video": ["ppg", "video"], "GSR+PPG+Video": ["gsr", "ppg", "video"]}
UNIMODAL = ["GSR", "PPG", "Video"]
ALGORITHMS = {"regression": ["LR", "RF", "XGB", "SVR"], "classification": ["LOGREG", "RF", "XGB", "SVC"]}
BASELINE = {"regression": "LR", "classification": "LOGREG"}

# order of priority per modality (see Appendix). The AUs in order of the visual check (see Thesis)
AUS = ["45", "14", "05", "26", "01", "02", "12", "06", "07", "17", "04", "25", "20"]
PRIORITY = {
    "gsr": ["gsr_scl_mean", "gsr_scr_per_min", "gsr_scr_amp_mean", "gsr_scr_rise_mean", "gsr_scl_sd",
            "gsr_scr_amp_sum_per_min", "gsr_scr_rise_sum_per_min", "gsr_scr_amp_max", "gsr_scl_slope"],
    "ppg": ["ppg_mean_rr", "ppg_ln_rmssd", "ppg_sdnn", "ppg_pnn50", "ppg_ln_hf", "ppg_lf", "ppg_lf_hf"],
    "video": [],
}
for au in AUS:
    PRIORITY["video"] += [f"video_au{au}_r", f"video_au{au}_c"]
PRIORITY["video"] += ["video_blink_per_min", "video_head_motion", "video_head_rx_sd", "video_head_ry_sd", "video_head_rz_sd"]


# Small functions
def by_number(participants):
    return sorted(participants, key=lambda p: int(p[1:]))
def target(task):
    if task == "regression":
        return "rating"
    return "y_class"
def bootstrap_rows(n):
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
def balanced_accuracy(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    recalls = []
    for k in range(3):
        if np.any(y == k):
            recalls.append(np.mean(pred[y == k] == k))
    return float(np.mean(recalls))
def score(task, y, pred):
    # MAE for regression, balanced accuracy for classification
    if task == "regression":
        return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float))))
    return balanced_accuracy(y, pred)
def best_of(task, scores):
    # name of the best model: lowest MAE or highest balanced accuracy
    if task == "regression":
        return scores.idxmin()
    return scores.idxmax()
def metrics(task, y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if task == "regression":
        error = np.abs(y - pred)
        result = {"MAE": error.mean(), "Within1": np.mean(error <= 1), "R2": np.nan, "Spearman": np.nan}
        if np.std(pred) > 0:
            result["R2"] = r2_score(y, pred)
            result["Spearman"] = spearmanr(y, pred)[0]
        return result
    result = {"BalAcc": balanced_accuracy(y, pred), "Accuracy": np.mean(y == pred)}
    for k in range(3):
        result[f"Recall_{k}"] = np.mean(pred[y == k] == k)
    return result
def save(table, name, index=False):
    table.to_csv(os.path.join(OUT_DIR, name), index=index)
def load_data():
    final = pd.read_csv(os.path.join(OUT_DIR, "final_sample.csv"))
    split = pd.read_csv(os.path.join(OUT_DIR, "holdout_split.csv"))
    dev_ids = split.loc[split["set"] == "development", "participant"]
    holdout_ids = split.loc[split["set"] == "holdout", "participant"]
    dev = final[final["participant"].isin(dev_ids)].reset_index(drop=True)
    test = final[final["participant"].isin(holdout_ids)].reset_index(drop=True)
    with open(os.path.join(OUT_DIR, "feature_lists.json")) as f:
        feature_lists = json.load(f)
    return final, dev, test, feature_lists
def columns(feature_lists, feature_set):
    cols = []
    for modality in FEATURE_SETS[feature_set]:
        cols += feature_lists[modality]
    return cols


# 1. Hold-out split, CV folds and correlation filter

def prepare():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(os.path.join(OUT_DIR, "holdout_split.csv")):
        sys.exit("The split already exists. Delete it yourself only if no model has been run on it.")
    final = pd.read_csv(FEATURE_FILE)
    final["y_class"] = pd.cut(final["rating"], CLASS_EDGES, labels=False).astype(int)

    # hold-out split by participant, stratified on thirds of the participant-mean rating, stratified to keep it comparable
    mean_rating = final.groupby("participant")["rating"].mean()
    third = pd.qcut(mean_rating.rank(method="first"), 3, labels=False)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=HOLDOUT, random_state=SEED)
    dev_rows, holdout_rows = next(splitter.split(mean_rating.index, third))
    split = pd.DataFrame({"participant": mean_rating.index, "set": "development"})
    split.loc[holdout_rows, "set"] = "holdout"
    dev_ids = np.array(mean_rating.index[dev_rows])

    # outer folds of the development participants, repeated with another seed
    folds = []
    for repeat in range(1, N_REPEATS + 1):
        kfold = KFold(N_OUTER, shuffle=True, random_state=SEED + repeat)
        fold = 0
        for _, test_rows in kfold.split(dev_ids):
            fold += 1
            for participant in dev_ids[test_rows]:
                folds.append({"repeat": repeat, "fold": fold, "participant": participant})

    # correlation filter on the baseline-corrected features of the development participants
    dev = final[final["participant"].isin(dev_ids)]
    feature_lists, removed, pairs = {}, [], []
    for modality in MODALITIES:
        keep = [c + "_bc" for c in PRIORITY[modality]]
        rho = dev[keep].corr(method="spearman")
        for i in range(len(keep)):
            for j in range(i + 1, len(keep)):
                a, b = keep[i], keep[j]
                if abs(rho.loc[a, b]) > 0.8:
                    pairs.append({"modality": modality, "feature_1": a, "feature_2": b, "rho": rho.loc[a, b]})
        rho = rho.abs()
        while True:
            values = rho.loc[keep, keep].to_numpy().copy()
            np.fill_diagonal(values, 0)
            if values.max() <= CORR_THRESHOLD:
                break
            i, j = np.unravel_index(values.argmax(), values.shape)
            # keep is in order of priority, so the feature that comes later is removed
            if i > j:
                drop, kept = keep[i], keep[j]
            else:
                drop, kept = keep[j], keep[i]
            removed.append({"modality": modality, "removed": drop, "kept": kept, "abs_rho": values[i, j]})
            keep.remove(drop)
        feature_lists[modality] = keep

    final.to_csv(os.path.join(OUT_DIR, "final_sample.csv"), index=False)
    save(split, "holdout_split.csv")
    save(pd.DataFrame(folds), "cv_folds.csv")
    save(pd.DataFrame(removed), "feature_filter.csv")
    save(pd.DataFrame(pairs), "feature_pairs.csv")
    with open(os.path.join(OUT_DIR, "feature_lists.json"), "w") as f:
        json.dump(feature_lists, f, indent=1)


# 2. Models

def make_model(task, algorithm):
    # returns the model, its search space and whether it needs balanced sample weights
    rf_space = {"max_features": [0.2, 0.33, 0.5, 0.75, 1.0], "min_samples_leaf": randint(1, 11), "max_depth": [3, 5, 8, None]}
    xgb_space = {"n_estimators": randint(50, 401), "learning_rate": loguniform(0.01, 0.3), "max_depth": randint(1, 5),
                 "min_child_weight": randint(1, 11), "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.5, 0.5),
                 "reg_lambda": loguniform(0.1, 100)}
    svr_space = {"model__C": loguniform(0.01, 100), "model__epsilon": loguniform(0.01, 2), "model__gamma": loguniform(1e-4, 1)}
    svc_space = {"model__C": loguniform(0.01, 100), "model__gamma": loguniform(1e-4, 1)}

    if algorithm == "LR":
        return LinearRegression(), None, False
    if algorithm == "LOGREG":
        model = LogisticRegression(max_iter=5000, class_weight="balanced")
        return Pipeline([("scale", StandardScaler()), ("model", model)]), None, False
    if algorithm == "RF" and task == "regression":
        return RandomForestRegressor(n_estimators=RF_TREES, random_state=SEED, n_jobs=1), rf_space, False
    if algorithm == "RF":
        model = RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced", random_state=SEED, n_jobs=1)
        return model, rf_space, False
    if algorithm == "XGB" and task == "regression":
        model = XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=1)
        return model, xgb_space, False
    if algorithm == "XGB":
        # XGBoost has no class_weight, so balanced sample weights are given to fit()
        model = XGBClassifier(objective="multi:softprob", tree_method="hist", random_state=SEED, n_jobs=1)
        return model, xgb_space, True
    if algorithm == "SVR":
        return Pipeline([("scale", StandardScaler()), ("model", SVR(kernel="rbf"))]), svr_space, False
    if algorithm == "SVC":
        model = SVC(kernel="rbf", class_weight="balanced")
        return Pipeline([("scale", StandardScaler()), ("model", model)]), svc_space, False


def inner_folds(groups):
    # participant-grouped inner folds
    participants = np.unique(groups)
    kfold = KFold(N_INNER, shuffle=True, random_state=SEED)
    folds = []
    for train_ids, val_ids in kfold.split(participants):
        train_rows = np.where(np.isin(groups, participants[train_ids]))[0]
        val_rows = np.where(np.isin(groups, participants[val_ids]))[0]
        folds.append((train_rows, val_rows))
    return folds


def tune(train, cols, task, algorithm):
    # random search on the inner folds, refit on all training participants
    # returns the fitted model, the inner-CV score of the chosen setting and the chosen hyperparameters
    model, space, weighted = make_model(task, algorithm)
    X, y = train[cols].to_numpy(), train[target(task)].to_numpy()
    folds = inner_folds(train["participant"].to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # the baselines are not tuned, their inner-CV score uses the same inner folds
        if space is None:
            scores = []
            for train_rows, val_rows in folds:
                fold_model = make_model(task, algorithm)[0].fit(X[train_rows], y[train_rows])
                scores.append(score(task, y[val_rows], fold_model.predict(X[val_rows])))
            return model.fit(X, y), float(np.mean(scores)), {}

        if task == "regression":
            scoring = "neg_mean_absolute_error"
        else:
            scoring = "balanced_accuracy"
        search = RandomizedSearchCV(model, space, n_iter=N_ITER, scoring=scoring, cv=folds, refit=True,
                                    random_state=SEED, n_jobs=1)
        if weighted:
            search.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            search.fit(X, y)

    inner_score = search.best_score_
    if task == "regression":
        inner_score = -inner_score
    params = {}
    for name, value in search.best_params_.items():
        params[name] = value.item() if hasattr(value, "item") else value
    return search.best_estimator_, float(inner_score), params


# 3. Repeated nested CV on the development set

def run_fold(dev, feature_lists, test_ids, task, repeat, fold):
    test = dev[dev["participant"].isin(test_ids)]
    train = dev[~dev["participant"].isin(test_ids)]
    predictions, inner = [], []
    for feature_set in FEATURE_SETS:
        cols = columns(feature_lists, feature_set)
        for algorithm in ALGORITHMS[task]:
            model, inner_score, params = tune(train, cols, task, algorithm)
            predictions.append(pd.DataFrame({"participant": test["participant"].to_numpy(), "task": test["task"].to_numpy(),
                                             "y": test[target(task)].to_numpy(), "repeat": repeat, "fold": fold,
                                             "feature_set": feature_set, "algorithm": algorithm,
                                             "pred": model.predict(test[cols].to_numpy())}))
            inner.append({"repeat": repeat, "fold": fold, "feature_set": feature_set, "algorithm": algorithm,
                          "n_features": len(cols), "inner_score": inner_score, "params": json.dumps(params)})
    return pd.concat(predictions), pd.DataFrame(inner)


def cv(task):
    _, dev, _, feature_lists = load_data()
    folds = pd.read_csv(os.path.join(OUT_DIR, "cv_folds.csv"))
    os.makedirs(os.path.join(OUT_DIR, "cv"), exist_ok=True)
    for repeat in sorted(folds["repeat"].unique()):
        path = os.path.join(OUT_DIR, "cv", f"{task}_predictions_repeat{repeat}.csv")
        # laptop crashed once, so the run can be repeated and the finished repeats are skipped
        if os.path.exists(path):
            continue
        jobs = []
        for fold, group in folds[folds["repeat"] == repeat].groupby("fold"):
            jobs.append(delayed(run_fold)(dev, feature_lists, set(group["participant"]), task, repeat, fold))
        output = Parallel(n_jobs=-1)(jobs)
        pd.concat([predictions for predictions, _ in output]).to_csv(path, index=False)
        pd.concat([inner for _, inner in output]).to_csv(
            os.path.join(OUT_DIR, "cv", f"{task}_inner_repeat{repeat}.csv"), index=False)
        print(f"{task}: repeat {repeat} done")


# 4. CV results and model selection

def cv_arrays(task):
    # per model: reported ratings [participant, task] and predictions [repeat, participant, task]
    files = glob.glob(os.path.join(OUT_DIR, "cv", f"{task}_predictions_repeat*.csv"))
    preds = pd.concat(pd.read_csv(f) for f in files)
    preds["model"] = preds["feature_set"] + " | " + preds["algorithm"]
    participants = by_number(preds["participant"].unique())
    preds["participant"] = pd.Categorical(preds["participant"], participants, ordered=True)
    preds["task"] = pd.Categorical(preds["task"], TASKS, ordered=True)
    preds = preds.sort_values(["model", "repeat", "participant", "task"])
    n_repeats, n = preds["repeat"].nunique(), len(participants)
    arrays = {}
    for model_name, group in preds.groupby("model", sort=False):
        y = group["y"].to_numpy()[:n * 3].reshape(n, 3)
        pred = group["pred"].to_numpy().reshape(n_repeats, n, 3)
        arrays[model_name] = (y, pred)
    return preds, participants, arrays


def boot_cv(task, Y, P, rows):
    # main measure in every bootstrap resample of participants, averaged over the repeats
    # (computed with arrays for all resamples at once, a loop over the 1000 resamples is very slow)
    if task == "regression":
        mae_per_participant = np.abs(Y[None] - P).mean(axis=2).mean(axis=0)
        return mae_per_participant[rows].mean(axis=1)
    k = np.arange(3)
    n_class = (Y[:, :, None] == k).sum(axis=1)                                   # [participant, class]
    n_hit = ((Y[None, :, :, None] == k) & (P[:, :, :, None] == k)).sum(axis=2)   # [repeat, participant, class]
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = n_hit[:, rows, :].sum(axis=2) / n_class[rows].sum(axis=1)[None]
    return np.nanmean(recall, axis=2).mean(axis=0)


def median_reference(dev, folds, participants, n_repeats):
    # constant prediction: the median rating of the training participants of every outer fold
    P = np.zeros((n_repeats, len(participants), 3))
    for r, repeat in enumerate(sorted(folds["repeat"].unique())):
        for _, group in folds[folds["repeat"] == repeat].groupby("fold"):
            test = set(group["participant"])
            median = np.median(dev.loc[~dev["participant"].isin(test), "rating"])
            for j, participant in enumerate(participants):
                if participant in test:
                    P[r, j, :] = median
    return P


def evaluate(task):
    _, dev, _, _ = load_data()
    preds, participants, arrays = cv_arrays(task)
    preds.to_csv(os.path.join(OUT_DIR, f"cv_{task}_predictions.csv"), index=False)
    files = glob.glob(os.path.join(OUT_DIR, "cv", f"{task}_inner_repeat*.csv"))
    inner = pd.concat(pd.read_csv(f) for f in files)
    inner["model"] = inner["feature_set"] + " | " + inner["algorithm"]
    rows = bootstrap_rows(len(participants))
    if task == "regression":
        main = "MAE"
        Y, P_first = next(iter(arrays.values()))
        folds = pd.read_csv(os.path.join(OUT_DIR, "cv_folds.csv"))
        arrays["median"] = (Y, median_reference(dev, folds, participants, P_first.shape[0]))
    else:
        main = "BalAcc"
    boots = {}
    for model_name, (Y_model, P) in arrays.items():
        boots[model_name] = boot_cv(task, Y_model, P, rows)

    def difference(model_1, model_0):
        # difference in the main measure (mean over the repeats) with the bootstrap interval
        Y_model, P1 = arrays[model_1]
        P0 = arrays[model_0][1]
        differences = []
        for r in range(len(P1)):
            differences.append(score(task, Y_model.ravel(), P1[r].ravel()) - score(task, Y_model.ravel(), P0[r].ravel()))
        low, high = np.percentile(boots[model_1] - boots[model_0], [2.5, 97.5])
        return np.mean(differences), low, high

    table = []
    for model_name, (Y_model, P) in arrays.items():
        if model_name == "median":
            continue
        feature_set, algorithm = model_name.split(" | ")
        per_repeat = pd.DataFrame([metrics(task, Y_model.ravel(), P[r].ravel()) for r in range(len(P))])
        row = {"model": model_name, "feature_set": feature_set, "algorithm": algorithm}
        for c in per_repeat:
            row[c] = per_repeat[c].mean()
            row[c + "_sd"] = per_repeat[c].std(ddof=1)
        row[main + "_low"], row[main + "_high"] = np.percentile(boots[model_name], [2.5, 97.5])
        if task == "regression":
            for i, t in enumerate(TASKS):
                row[f"MAE_{t}"] = np.abs(Y_model[None, :, i] - P[:, :, i]).mean()
        model_inner = inner[inner["model"] == model_name]
        row["n_features"] = int(model_inner["n_features"].iloc[0])
        row["inner_mean"] = model_inner["inner_score"].mean()
        row["inner_sd"] = model_inner["inner_score"].std(ddof=1)
        if algorithm != BASELINE[task]:
            row["d_baseline"], row["d_baseline_low"], row["d_baseline_high"] = difference(
                model_name, f"{feature_set} | {BASELINE[task]}")
        if task == "regression":
            row["d_median"], row["d_median_low"], row["d_median_high"] = difference(model_name, "median")
        table.append(row)
    results = pd.DataFrame(table).set_index("model")

    # selection: per feature set the tuned model with the best inner-CV score (the outer folds are not used)
    selected_names = []
    for feature_set in FEATURE_SETS:
        tuned = results[(results["feature_set"] == feature_set) & (results["algorithm"] != BASELINE[task])]
        selected_names.append(best_of(task, tuned["inner_mean"]))
    results["selected"] = results.index.isin(selected_names)
    if task == "regression":
        results["median_MAE"] = np.abs(Y[None] - arrays["median"][1]).mean()

    # RQ2: best fusion model against the best unimodal model, both chosen on the inner-CV score
    selected = results.loc[selected_names]
    is_unimodal = selected["feature_set"].isin(UNIMODAL)
    best_unimodal = best_of(task, selected.loc[is_unimodal, "inner_mean"])
    best_fusion = best_of(task, selected.loc[~is_unimodal, "inner_mean"])
    d, low, high = difference(best_fusion, best_unimodal)

    save(results, f"cv_{task}_all_models.csv", index=True)
    save(selected, f"cv_{task}_selected.csv", index=True)
    rq2 = {"best_unimodal": best_unimodal, "best_fusion": best_fusion, "difference": d, "low": low, "high": high}
    save(pd.DataFrame([rq2]), f"cv_{task}_rq2.csv")


# 5. Hold-out set (only runned once)

def holdout(task):
    path = os.path.join(OUT_DIR, f"holdout_{task}_predictions.csv")
    # ran once
    if os.path.exists(path):
        sys.exit("The hold-out set has already been used for this task. It may be used only once.")
    _, dev, test, feature_lists = load_data()
    selected = pd.read_csv(os.path.join(OUT_DIR, f"cv_{task}_selected.csv"))

    # the selected model and the baseline of every feature set
    to_fit = []
    for row in selected.itertuples():
        to_fit.append((row.feature_set, row.algorithm, "selected"))
        to_fit.append((row.feature_set, BASELINE[task], "baseline"))

    predictions, hyperparameters = [], []
    for feature_set, algorithm, role in to_fit:
        cols = columns(feature_lists, feature_set)
        model, _, params = tune(dev, cols, task, algorithm)
        predictions.append(pd.DataFrame({"participant": test["participant"], "task": test["task"], "y": test[target(task)],
                                         "model": f"{feature_set} | {algorithm}", "feature_set": feature_set,
                                         "algorithm": algorithm, "role": role,
                                         "pred": model.predict(test[cols].to_numpy())}))
        hyperparameters.append({"model": f"{feature_set} | {algorithm}", "params": json.dumps(params)})
    save(pd.concat(predictions), f"holdout_{task}_predictions.csv")
    save(pd.DataFrame(hyperparameters), f"holdout_{task}_hyperparameters.csv")


# 6. Results: references, RQ2, error analysis (RQ3), feature associations (nothing is fitted here)

def holdout_boot(task, preds, participants, rows):
    # main measure in every bootstrap resample of the hold-out participants
    per_participant = [preds[preds["participant"] == p] for p in participants]
    values = []
    for resample in rows:
        sample = pd.concat([per_participant[k] for k in resample])
        values.append(score(task, sample["y"].to_numpy(), sample["pred"].to_numpy()))
    return np.array(values)


def holdout_results(task, dev, cv_rq2):
    all_preds = pd.read_csv(os.path.join(OUT_DIR, f"holdout_{task}_predictions.csv"))
    selected = pd.read_csv(os.path.join(OUT_DIR, f"cv_{task}_selected.csv")).set_index("feature_set")
    participants = by_number(all_preds["participant"].unique())
    rows = bootstrap_rows(len(participants))
    main = "MAE" if task == "regression" else "BalAcc"

    # the constant median of the development set is the reference for regression
    windows = all_preds.drop_duplicates(["participant", "task"])[["participant", "task", "y"]]
    median_preds = windows.assign(pred=dev["rating"].median())

    def preds_of(model_name):
        if model_name == "median":
            return median_preds
        return all_preds[all_preds["model"] == model_name]

    boots = {}

    def boot(model_name):
        if model_name not in boots:
            boots[model_name] = holdout_boot(task, preds_of(model_name), participants, rows)
        return boots[model_name]

    table = []
    for feature_set in FEATURE_SETS:
        models = {"selected": selected.loc[feature_set, "model"], "baseline": f"{feature_set} | {BASELINE[task]}"}
        comparisons = [("selected", "baseline")]
        if task == "regression":
            models["median"] = "median"
            comparisons += [("selected", "median"), ("baseline", "median")]

        row = {"feature_set": feature_set, "selected": selected.loc[feature_set, "algorithm"]}
        for role, model_name in models.items():
            preds = preds_of(model_name)
            for name, value in metrics(task, preds["y"], preds["pred"]).items():
                row[f"{role}_{name}"] = value
            row[f"{role}_{main}_low"], row[f"{role}_{main}_high"] = np.percentile(boot(model_name), [2.5, 97.5])
        for a, b in comparisons:
            row[f"d_{a}_{b}"] = row[f"{a}_{main}"] - row[f"{b}_{main}"]
            low, high = np.percentile(boot(models[a]) - boot(models[b]), [2.5, 97.5])
            row[f"d_{a}_{b}_low"], row[f"d_{a}_{b}_high"] = low, high

        preds = preds_of(models["selected"])
        row["pred_min"], row["pred_max"] = preds["pred"].min(), preds["pred"].max()
        if task == "regression":
            for t in TASKS:
                x = preds[preds["task"] == t]
                row[f"MAE_{t}"] = np.abs(x["y"] - x["pred"]).mean()
                row[f"signed_error_{t}"] = (x["pred"] - x["y"]).mean()
        row[f"cv_{main}"] = selected.loc[feature_set, main]
        row[f"cv_{main}_low"] = selected.loc[feature_set, main + "_low"]
        row[f"cv_{main}_high"] = selected.loc[feature_set, main + "_high"]
        table.append(row)
    save(pd.DataFrame(table), f"holdout_{task}.csv")

    # RQ2 on the hold-out set (same two models as in the CV)
    best_unimodal, best_fusion = cv_rq2["best_unimodal"], cv_rq2["best_fusion"]
    fusion, unimodal = preds_of(best_fusion), preds_of(best_unimodal)
    d = score(task, fusion["y"], fusion["pred"]) - score(task, unimodal["y"], unimodal["pred"])
    low, high = np.percentile(boot(best_fusion) - boot(best_unimodal), [2.5, 97.5])
    return {"task": task, "best_unimodal": best_unimodal, "best_fusion": best_fusion,
            "cv_difference": cv_rq2["difference"], "cv_low": cv_rq2["low"], "cv_high": cv_rq2["high"],
            "holdout_difference": d, "holdout_low": low, "holdout_high": high}


def spearman(x, y):
    if np.std(x) > 0 and np.std(y) > 0:
        return float(spearmanr(x, y)[0])
    return np.nan


def partial_spearman(x, y, z):
    # Spearman correlation of x and y, controlling for z
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    residual_x = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    residual_y = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(residual_x, residual_y)[0, 1])


def error_analysis(final, questionnaire):
    # best regression model = the selected model with the lowest inner-CV MAE
    selected = pd.read_csv(os.path.join(OUT_DIR, "cv_regression_selected.csv"), index_col=0)
    best = selected["inner_mean"].idxmin()
    cv_preds = pd.read_csv(os.path.join(OUT_DIR, "cv_regression_predictions.csv"))
    holdout_preds = pd.read_csv(os.path.join(OUT_DIR, "holdout_regression_predictions.csv"))
    sets = {"development": cv_preds[cv_preds["model"] == best], "holdout": holdout_preds[holdout_preds["model"] == best]}
    groups, statistics, rq3, all_windows = [], [], [], []

    for set_name, preds in sets.items():
        # one prediction per window (development: mean over the repeats)
        w = preds.groupby(["participant", "task"]).agg(y=("y", "first"), pred=("pred", "mean")).reset_index()
        w["abs_error"] = (w["y"] - w["pred"]).abs()
        w["signed_error"] = w["pred"] - w["y"]
        w = w.merge(questionnaire[["participant", "age", "gender"]], on="participant", how="left")
        all_windows.append(w.assign(set=set_name))

        participants = by_number(w["participant"].unique())
        per_participant = {p: w[w["participant"] == p] for p in participants}
        rows = bootstrap_rows(len(participants))

        def interval(fun):
            # 95% bootstrap interval over participants
            values = []
            for resample in rows:
                sample = pd.concat([per_participant[participants[k]] for k in resample])
                values.append(fun(sample))
            return np.nanpercentile(values, [2.5, 97.5])

        # error per task and per gender
        for column, levels in [("task", TASKS), ("gender", sorted(w["gender"].dropna().unique()))]:
            for level in levels:
                part = w[w[column] == level]
                row = {"set": set_name, "group": column, "level": level, "n_participants": part["participant"].nunique()}
                for error in ["abs_error", "signed_error"]:
                    row[error] = part[error].mean()
                    row[error + "_low"], row[error + "_high"] = interval(lambda s: s.loc[s[column] == level, error].mean())
                groups.append(row)

        checks = {
            "Spearman absolute error vs age": lambda s: spearman(s["abs_error"], s["age"]),
            "Spearman signed error vs reported rating": lambda s: spearman(s["signed_error"], s["y"]),
            "Slope of predicted on reported rating": lambda s: float(np.polyfit(s["y"], s["pred"], 1)[0]),
            "SD of predicted ratings": lambda s: float(s["pred"].std(ddof=1)),
            "SD of reported ratings": lambda s: float(s["y"].std(ddof=1)),
        }
        for name, fun in checks.items():
            low, high = interval(fun)
            statistics.append({"set": set_name, "statistic": name, "estimate": fun(w), "low": low, "high": high})

        # RQ3: MAE per participant against the PSS-10 score
        per_person = w.groupby("participant")["abs_error"].mean().rename("mae").to_frame()
        per_person["mean_rating"] = final.groupby("participant")["rating"].mean()
        per_person["pss10"] = questionnaire.set_index("participant")["pss10"]
        values = per_person.dropna().to_numpy()   # columns: mae, mean_rating, pss10
        rq3_checks = {
            "Spearman MAE vs PSS-10": lambda v: spearman(v[:, 0], v[:, 2]),
            "Partial Spearman MAE vs PSS-10, controlling for the mean rating": lambda v: partial_spearman(v[:, 0], v[:, 2], v[:, 1]),
        }
        for name, fun in rq3_checks.items():
            boot = [fun(values[resample]) for resample in bootstrap_rows(len(values))]
            rq3.append({"set": set_name, "statistic": name, "n": len(values), "estimate": fun(values),
                        "low": np.nanpercentile(boot, 2.5), "high": np.nanpercentile(boot, 97.5)})

    print("best regression model:", best)
    save(pd.DataFrame(groups), "error_by_group.csv")
    save(pd.DataFrame(statistics), "error_statistics.csv")
    save(pd.DataFrame(rq3), "rq3.csv")
    save(pd.concat(all_windows), "window_errors.csv")


def confusion_matrices():
    # best classification model = the selected model with the highest inner-CV balanced accuracy
    selected = pd.read_csv(os.path.join(OUT_DIR, "cv_classification_selected.csv"), index_col=0)
    best = selected["inner_mean"].idxmax()
    cv_preds = pd.read_csv(os.path.join(OUT_DIR, "cv_classification_predictions.csv"))
    holdout_preds = pd.read_csv(os.path.join(OUT_DIR, "holdout_classification_predictions.csv"))
    sets = {"development": cv_preds[cv_preds["model"] == best], "holdout": holdout_preds[holdout_preds["model"] == best]}
    for set_name, preds in sets.items():
        matrix = pd.crosstab(preds["y"], preds["pred"]).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
        save(matrix, f"confusion_{set_name}.csv", index=True)
    print("best classification model:", best)


def feature_associations(dev, feature_lists):
    # Spearman rho of every feature with the rating, also within the tasks, and the share of variance explained by the task
    cols = []
    for modality in MODALITIES:
        cols += feature_lists[modality]
    participants = by_number(dev["participant"].unique())
    rows_of = {p: np.where(dev["participant"].to_numpy() == p)[0] for p in participants}
    resamples = bootstrap_rows(len(participants))
    task = dev["task"].to_numpy()
    y = dev["rating"].to_numpy(float)
    y_within = y - pd.Series(y).groupby(task).transform("mean").to_numpy()

    table = []
    for c in cols:
        x = dev[c].to_numpy(float)
        x_within = x - pd.Series(x).groupby(task).transform("mean").to_numpy()
        boot, boot_within = [], []
        for resample in resamples:
            r = np.concatenate([rows_of[participants[k]] for k in resample])
            boot.append(spearman(x[r], y[r]))
            boot_within.append(spearman(x_within[r], y_within[r]))
        ss_task = 0
        for t in np.unique(task):
            ss_task += ((x[task == t].mean() - x.mean()) ** 2) * (task == t).sum()
        table.append({"feature": c[:-3], "modality": c.split("_")[0],
                      "rho": spearman(x, y), "rho_low": np.nanpercentile(boot, 2.5), "rho_high": np.nanpercentile(boot, 97.5),
                      "rho_within_task": spearman(x_within, y_within), "rho_within_low": np.nanpercentile(boot_within, 2.5),
                      "rho_within_high": np.nanpercentile(boot_within, 97.5), "eta2_task": ss_task / ((x - x.mean()) ** 2).sum()})
    save(pd.DataFrame(table), "feature_associations.csv")


def results():
    final, dev, _, feature_lists = load_data()
    questionnaire = pd.read_csv(QUESTIONNAIRE_FILE)
    rq2 = []
    for task in ["regression", "classification"]:
        cv_rq2 = pd.read_csv(os.path.join(OUT_DIR, f"cv_{task}_rq2.csv")).iloc[0]
        rq2.append(holdout_results(task, dev, cv_rq2))
    save(pd.DataFrame(rq2), "rq2.csv")
    error_analysis(final, questionnaire)
    confusion_matrices()
    feature_associations(dev, feature_lists)


# 7. Permutation importance

def shuffle_importance(task, model, X, y, groups, n_perm, rng):
    # worsening of the main measure when the columns of a group are shuffled (one value per permutation)
    base = score(task, y, model.predict(X))
    sign = 1 if task == "regression" else -1
    out = {}
    for name, col_numbers in groups:
        values = []
        for _ in range(n_perm):
            X_shuffled = X.copy()
            X_shuffled[:, col_numbers] = X[rng.permutation(len(X))][:, col_numbers]
            values.append(sign * (score(task, y, model.predict(X_shuffled)) - base))
        out[name] = values
    return out


def modality_groups(cols):
    groups = []
    for modality in MODALITIES:
        col_numbers = [j for j, c in enumerate(cols) if c.startswith(modality)]
        if col_numbers:
            groups.append((modality, col_numbers))
    return groups


def feature_groups(cols):
    return [(c, [j]) for j, c in enumerate(cols)]


def check_refit(model, X, saved, message):
    # the refit has to give the saved predictions
    if np.abs(model.predict(X).astype(float) - saved.to_numpy(float)).max() > 1e-6:
        sys.exit(message)


def cv_importance(task, feature_sets, by_modality):
    # refit the selected model in every outer fold with its saved hyperparameters and shuffle on the test fold
    _, dev, _, feature_lists = load_data()
    selected = pd.read_csv(os.path.join(OUT_DIR, f"cv_{task}_selected.csv")).set_index("feature_set")
    folds = pd.read_csv(os.path.join(OUT_DIR, "cv_folds.csv"))
    rng = np.random.default_rng(SEED)
    rows = []
    for feature_set in feature_sets:
        algorithm = selected.loc[feature_set, "algorithm"]
        cols = columns(feature_lists, feature_set)
        groups = modality_groups(cols) if by_modality else feature_groups(cols)
        for repeat in sorted(folds["repeat"].unique()):
            inner = pd.read_csv(os.path.join(OUT_DIR, "cv", f"{task}_inner_repeat{repeat}.csv"))
            saved = pd.read_csv(os.path.join(OUT_DIR, "cv", f"{task}_predictions_repeat{repeat}.csv"))
            for fold in sorted(folds.loc[folds["repeat"] == repeat, "fold"].unique()):
                test_ids = set(folds.loc[(folds["repeat"] == repeat) & (folds["fold"] == fold), "participant"])
                test = dev[dev["participant"].isin(test_ids)]
                train = dev[~dev["participant"].isin(test_ids)]

                this_model = (inner["fold"] == fold) & (inner["feature_set"] == feature_set) & (inner["algorithm"] == algorithm)
                params = json.loads(inner.loc[this_model, "params"].iloc[0])
                model, _, weighted = make_model(task, algorithm)
                model = model.set_params(**params)
                y_train = train[target(task)].to_numpy()
                if weighted:
                    model.fit(train[cols].to_numpy(), y_train, sample_weight=compute_sample_weight("balanced", y_train))
                else:
                    model.fit(train[cols].to_numpy(), y_train)

                X, y = test[cols].to_numpy(), test[target(task)].to_numpy()
                this_model = (saved["fold"] == fold) & (saved["feature_set"] == feature_set) & (saved["algorithm"] == algorithm)
                saved_preds = saved[this_model].set_index(["participant", "task"])["pred"]
                saved_preds = saved_preds.loc[list(zip(test["participant"], test["task"]))]
                check_refit(model, X, saved_preds, f"The refit does not give the saved predictions ({feature_set}, repeat {repeat}, fold {fold})")

                for name, values in shuffle_importance(task, model, X, y, groups, N_PERM_CV, rng).items():
                    rows.append({"feature_set": feature_set, "repeat": repeat, "fold": fold, "feature": name,
                                 "importance": np.mean(values)})
        print(task, feature_set, "done")
    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby(["feature_set", "feature"])["importance"].agg(mean="mean", sd=lambda x: x.std(ddof=1))
    return summary.reset_index()


def holdout_importance(task):
    # refit exactly as in holdout(), check the saved predictions, shuffle on the hold-out set
    _, dev, test, feature_lists = load_data()
    selected = pd.read_csv(os.path.join(OUT_DIR, f"cv_{task}_selected.csv")).set_index("feature_set")
    saved = pd.read_csv(os.path.join(OUT_DIR, f"holdout_{task}_predictions.csv"))
    rng = np.random.default_rng(SEED)
    y = test[target(task)].to_numpy()
    rows = []
    for feature_set in ["GSR", "PPG", "Video", "GSR+PPG+Video", "GSR+PPG", "GSR+Video", "PPG+Video"]:
        cols = columns(feature_lists, feature_set)
        model, _, _ = tune(dev, cols, task, selected.loc[feature_set, "algorithm"])
        X = test[cols].to_numpy()
        saved_preds = saved[saved["model"] == selected.loc[feature_set, "model"]].set_index(["participant", "task"])["pred"]
        saved_preds = saved_preds.loc[list(zip(test["participant"], test["task"]))]
        check_refit(model, X, saved_preds, f"The refit does not give the saved hold-out predictions ({feature_set})")

        # fusion sets: first the modalities as a group, then every feature
        groups = feature_groups(cols)
        if len(FEATURE_SETS[feature_set]) > 1:
            groups = modality_groups(cols) + groups
        for name, values in shuffle_importance(task, model, X, y, groups, N_PERM_HOLDOUT, rng).items():
            rows.append({"feature_set": feature_set, "feature": name, "mean": np.mean(values), "sd": np.std(values, ddof=1)})
        print(task, feature_set, "done")
    return pd.DataFrame(rows)


def importance(task):
    save(cv_importance(task, ["GSR+PPG+Video"], by_modality=True), f"importance_{task}_cv_modalities.csv")
    save(cv_importance(task, ["GSR", "PPG", "Video", "GSR+PPG+Video"], by_modality=False), f"importance_{task}_cv_features.csv")
    save(holdout_importance(task), f"importance_{task}_holdout.csv")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else None
    task = sys.argv[2] if len(sys.argv) > 2 else None
    if step == "prepare":
        prepare()
    elif step == "results":
        results()
    elif step == "cv" and task in ALGORITHMS:
        cv(task)
    elif step == "evaluate" and task in ALGORITHMS:
        evaluate(task)
    elif step == "holdout" and task in ALGORITHMS:
        holdout(task)
    elif step == "importance" and task in ALGORITHMS:
        importance(task)
    else:
        print(__doc__)
