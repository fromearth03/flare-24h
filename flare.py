"""Will this sunspot group produce an M or X flare in the next 24 hours?

Train on solar cycle 24, test on solar cycle 25.
Data: SHARP magnetic field summaries from NASA SDO/HMI (JSOC, Stanford) and the NOAA flare list (HEK, Lockheed Martin).
"""
import concurrent.futures as cf
import json
import pathlib
import time
import urllib.parse
import urllib.request

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, DATA = pathlib.Path("results"), pathlib.Path("data")
MAGNETIC = ["USFLUX", "TOTUSJH", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "MEANPOT", "SHRGT45", "MEANSHR",
            "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZH", "MEANJZD", "MEANALP", "R_VALUE", "AREA_ACR"]
KEYS = ["HARPNUM", "T_REC", "NOAA_ARS", "LON_FWT", "QUALITY"] + MAGNETIC
LIMIT = 1e-5  # M1.0 in W/m2
# Until GOES-16 took over in December 2019, NOAA multiplied the measured flux by 0.7.
# Dividing it out puts both solar cycles on one scale.
GOES16_START = pd.Timestamp("2019-12-09")


def get(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as reply:
                return json.loads(reply.read().decode("utf8", "replace"), strict=False)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def sharp_month(month):
    path = DATA / f"sharp_{month:%Y%m}.csv"
    if path.exists():
        return pd.read_csv(path)
    query = f"hmi.sharp_cea_720s[][{month:%Y.%m.%d}_TAI/{month.days_in_month}d@6h]"
    url = "http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info?" + urllib.parse.urlencode(
        {"op": "rs_list", "ds": query, "key": ",".join(KEYS)})
    reply = get(url)
    frame = pd.DataFrame({k["name"]: k["values"] for k in reply.get("keywords", [])})
    frame.to_csv(path, index=False)
    return frame


def flare_class(text):
    """'M2.5' becomes 2.5e-5 W/m2."""
    scale = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}
    try:
        return scale[text[0]] * float(text[1:] or 1)
    except (KeyError, ValueError, IndexError):
        return np.nan


def flares_month(month):
    path = DATA / f"flares_{month:%Y%m}.csv"
    if path.exists():
        return pd.read_csv(path)
    rows, page = [], 1
    end = month + pd.offsets.MonthBegin(1)
    while True:
        url = "https://www.lmsal.com/hek/her?" + urllib.parse.urlencode({
            "cosec": 2, "cmd": "search", "type": "column", "event_type": "fl", "event_starttime": f"{month:%Y-%m-%d}",
            "event_endtime": f"{end:%Y-%m-%d}", "event_coordsys": "helioprojective", "x1": -1200, "x2": 1200,
            "y1": -1200, "y2": 1200, "result_limit": 200, "page": page, "param0": "FRM_Name", "op0": "=",
            "value0": "SWPC", "return": "ar_noaanum,fl_goescls,event_starttime,event_peaktime"})
        found = get(url).get("result", [])
        rows += found
        if len(found) < 200:
            break
        page += 1
    frame = pd.DataFrame(rows, columns=["ar_noaanum", "fl_goescls", "event_starttime", "event_peaktime"])
    frame.to_csv(path, index=False)
    return frame


def clean_flares(frame):
    frame = frame.drop_duplicates(["event_peaktime", "fl_goescls"]).copy()
    frame["peak"] = pd.to_datetime(frame.event_peaktime, errors="coerce")
    frame["start"] = pd.to_datetime(frame.event_starttime, errors="coerce")
    frame["flux"] = frame.fl_goescls.astype(str).map(flare_class)
    frame.loc[frame.peak < GOES16_START, "flux"] /= 0.7
    frame["region"] = pd.to_numeric(frame.ar_noaanum, errors="coerce").fillna(0).astype(int)
    # Region numbers passed 9999 in 2002, and some lists still drop the leading 1.
    frame.loc[(frame.region > 0) & (frame.region < 10000), "region"] += 10000
    return frame.dropna(subset=["peak", "start", "flux"]).sort_values("start")


def clean_sharps(frame):
    frame = frame[frame.T_REC.astype(str).str.contains("TAI")].copy()
    frame["time"] = pd.to_datetime(frame.T_REC.str.replace("_TAI", ""), format="%Y.%m.%d_%H:%M:%S", errors="coerce")
    for name in MAGNETIC + ["LON_FWT", "HARPNUM"]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame = frame.dropna(subset=["time", "HARPNUM"] + MAGNETIC)
    frame = frame[frame.QUALITY.map(lambda q: int(str(q), 16)) < 0x10000]  # drop images flagged as bad
    # Near the edge of the disk the magnetic field measurements are not reliable.
    frame = frame[frame.LON_FWT.abs() <= 65]
    frame["regions"] = frame.NOAA_ARS.astype(str).map(lambda s: [int(p) for p in s.split(",") if p.strip().isdigit()])
    frame = frame[frame.regions.map(len) > 0]
    return frame.sort_values(["HARPNUM", "time"]).reset_index(drop=True)


def label(sharps, flares):
    """Add the answer (flare in the next 24 h) and the flare history (flares that already peaked)."""
    by_region = {r: (g.start.to_numpy(), g.peak.to_numpy(), g.flux.to_numpy()) for r, g in flares[flares.region > 0].groupby("region")}
    day = np.timedelta64(24, "h")
    target, history = [], []
    for when, regions in zip(sharps.time.to_numpy(), sharps.regions):
        own = [by_region[r] for r in regions if r in by_region]
        if not own:
            target.append(False)
            history.append([0.0] * 5)
            continue
        start, peak, flux = (np.concatenate(part) for part in zip(*own))
        past, big = peak <= when, flux >= LIMIT
        last = past & (peak > when - day)
        target.append(bool((big & (start > when) & (start <= when + day)).any()))
        history.append([last.sum(), flux[last].sum() * 1e5, (last & big).sum(), (past & big).sum(), flux[past].max() * 1e5 if past.any() else 0.0])
    sharps = sharps.copy()
    sharps["flare"] = target
    names = ["flares_24h", "flux_24h", "m_flares_24h", "m_flares_before", "largest_before"]
    sharps[names] = np.array(history, float)
    return sharps, names


def add_change(sharps):
    """Change of each magnetic value over the last 24 hours (4 steps of 6 hours) in the same region."""
    names = []
    group = sharps.groupby("HARPNUM")
    gap = sharps.time - group.time.shift(4)
    for name in ["USFLUX", "TOTUSJH", "TOTPOT", "R_VALUE", "AREA_ACR"]:
        column = f"{name}_change"
        sharps[column] = (sharps[name] - group[name].shift(4)).where(gap == pd.Timedelta(hours=24))
        names.append(column)
    return sharps, names


def skill(truth, call):
    """True skill statistic: hit rate minus false alarm rate. Always guessing one answer scores 0."""
    truth, call = np.asarray(truth, bool), np.asarray(call, bool)
    hit, miss = (truth & call).sum(), (truth & ~call).sum()
    false, right = (~truth & call).sum(), (~truth & ~call).sum()
    return {"tss": hit / max(hit + miss, 1) - false / max(false + right, 1), "caught": int(hit), "missed": int(miss),
            "false_alarms": int(false), "precision": hit / max(hit + false, 1), "recall": hit / max(hit + miss, 1)}


def best_cut(truth, score):
    cuts = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 300)))
    return max(cuts, key=lambda c: skill(truth, score >= c)["tss"])


def spread(truth, call, groups, repeats=300):
    """95 percent range of the skill, resampling whole regions because rows of one region are alike."""
    rng = np.random.default_rng(0)
    rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    scores = []
    for _ in range(repeats):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        scores.append(skill(truth[pick], call[pick])["tss"])
    return [round(float(v), 3) for v in np.percentile(scores, [2.5, 97.5])]


def main():
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    months = list(pd.date_range("2010-05-01", "2024-12-01", freq="MS"))
    with cf.ThreadPoolExecutor(3) as pool:
        sharps = pd.concat([f for f in pool.map(sharp_month, months) if len(f)], ignore_index=True)
        flares = pd.concat([f for f in pool.map(flares_month, months + [pd.Timestamp("2025-01-01")]) if len(f)], ignore_index=True)
    print("raw rows", len(sharps), len(flares), flush=True)
    flares = clean_flares(flares)
    sharps, history = label(clean_sharps(sharps), flares)
    sharps, change = add_change(sharps)
    year = sharps.time.dt.year
    # A region that crosses New Year stays on one side of the split.
    first = sharps.groupby("HARPNUM").time.transform("min").dt.year
    split = {"train": first <= 2014, "val": (first >= 2015) & (first <= 2019), "test": first >= 2020}
    train, val, test = (sharps[split[k]] for k in ("train", "val", "test"))
    sizes = {k: {"rows": int(v.sum()), "regions": int(sharps[v].HARPNUM.nunique()), "flare_rows": int(sharps[v].flare.sum())} for k, v in split.items()}
    print(sizes, flush=True)

    truth, groups = test.flare.to_numpy(), test.HARPNUM.to_numpy()
    result = {"data": sizes, "years": [int(year.min()), int(year.max())], "models": {}}
    score = {}

    def report(name, val_score, test_score):
        cut = best_cut(val.flare.to_numpy(), val_score)
        call = test_score >= cut
        numbers = {k: round(float(v), 3) for k, v in skill(truth, call).items()}
        numbers["tss_95_range"] = spread(truth, call, groups)
        result["models"][name] = numbers
        score[name] = test_score
        print(name, numbers, flush=True)

    # Baseline 1: a region that flared in the last 24 hours will flare again.
    call = test.m_flares_24h.to_numpy() > 0
    result["models"]["flared yesterday"] = {k: round(float(v), 3) for k, v in skill(truth, call).items()} | {"tss_95_range": spread(truth, call, groups)}
    # Baseline 2: one magnetic number.
    report("magnetic flux near the neutral line (R)", val.R_VALUE.to_numpy(), test.R_VALUE.to_numpy())

    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    columns = MAGNETIC + history
    linear.fit(train[columns], train.flare)
    report("logistic regression", linear.predict_proba(val[columns])[:, 1], linear.predict_proba(test[columns])[:, 1])

    for name, columns in {"boosted trees, magnetic only": MAGNETIC + change, "boosted trees, magnetic and history": MAGNETIC + change + history}.items():
        models = []
        for seed in range(5):
            model = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.02, num_leaves=15, min_child_samples=200, subsample=0.7,
                                       subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, seed=seed)
            model.fit(train[columns], train.flare, eval_set=[(val[columns], val.flare)], callbacks=[lgb.early_stopping(100, verbose=False)])
            models.append(model)
        on_val = np.mean([m.predict_proba(val[columns])[:, 1] for m in models], 0)
        on_test = np.mean([m.predict_proba(test[columns])[:, 1] for m in models], 0)
        report(name, on_val, on_test)

    calibrate = IsotonicRegression(out_of_bounds="clip").fit(on_val, val.flare)
    chance = calibrate.predict(on_test)
    base = train.flare.mean()
    brier, reference = np.mean((chance - truth) ** 2), np.mean((base - truth) ** 2)
    result["probability"] = {"brier": round(float(brier), 4), "brier_skill_against_average_rate": round(float(1 - brier / reference), 3)}
    importance = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in models], 0), columns).sort_values(ascending=False)
    result["most_used_inputs"] = (importance / importance.sum()).round(3).head(8).to_dict()
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(result["models"])
    values = [result["models"][n]["tss"] for n in names]
    ranges = np.abs(np.array([result["models"][n]["tss_95_range"] for n in names]).T - values)
    axes[0].barh(names, values, xerr=ranges, color=["#bdbdbd", "#bdbdbd", "#9ecae1", "#6baed6", "#d94801"], capsize=3)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="True skill statistic, solar cycle 25 (0 = no skill)", title="24 h forecast of M and X flares")
    bins = pd.cut(chance, [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0], include_lowest=True)
    table = pd.DataFrame({"said": chance, "was": truth}).groupby(bins, observed=True).agg(said=("said", "mean"), was=("was", "mean"), n=("was", "size"))
    table = table[table.n >= 30]
    axes[1].plot([0, 1], [0, 1], ":", color="grey")
    axes[1].plot(table.said, table.was, "o-", color="#d94801")
    axes[1].set(xlabel="forecast probability", ylabel="how often it flared", title="Are the probabilities honest?")
    figure.tight_layout()
    figure.savefig(OUT / "skill.png", dpi=130)
    sharps[["HARPNUM", "time", "flare"] + history].to_csv(OUT / "labels.csv.gz", index=False)


if __name__ == "__main__":
    main()
