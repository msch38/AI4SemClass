import pandas as pd
from sklearn.metrics import f1_score
import numpy as np


def risk_coverage_curve(correct, confidence):
    order = np.argsort(-confidence)  # most confident first
    errors = ~correct[order]
    cum_err = np.cumsum(errors)
    k = np.arange(1, len(correct) + 1)
    risk = cum_err / k  # error rate among covered samples
    coverage = k / len(correct)
    return coverage, risk

def get_aurc(correct, confidence):
    _, risk = risk_coverage_curve(correct, confidence)
    return risk.mean() # AURC = (1/n) * sum of risks


def bootstrap_metrics(correct, confidence, n_boot=1000, seed=42, alpha=0.05, threshold=0.9):
    rng = np.random.default_rng(seed)
    n = len(correct)
    vals = np.empty(n_boot)
    above = confidence >= threshold 
    n_above_obs = above.sum()
    cov_vals = np.empty(n_boot)
    prec_vals = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n) # resample with replacement
        vals[b] = get_aurc(correct[idx], confidence[idx])
        sel = above[idx]
        k_sel = sel.sum()
        cov_vals[b] = k_sel / n
        prec_vals[b] = correct[idx][sel].mean()

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]

    lo, hi = np.percentile(vals, q)
    point = get_aurc(correct, confidence)
    cov_lo, cov_hi = np.percentile(cov_vals, q)
    cov = n_above_obs / n
    prec_lo, prec_hi = np.percentile(prec_vals, q)
    prec = correct[above].sum() / n_above_obs
    return [point, lo, hi], [cov, cov_lo, cov_hi], [prec, prec_lo, prec_hi]


TOP_3_THRESHOLD = 0.8
RESULT_DIR = "data/output/results/"
RESULT_FILES = {
    "gbert": "gbert_pfwb_mnr_3e_64b_256d_pfwb.txt",
    "uniwue": "uniwue_pfwb_mnr_3e_64b_256d_pfwb.txt",
    "aari-v2": "aari-v2_pfwb_mnr_3e_64b_256d_pfwb.txt",
    "gbert-big": "gbert-big_pfwb_mnr_3e_64b_256d_pfwb.txt",
    "uniwue-big": "uniwue-big_pfwb_mnr_3e_64b_256d_pfwb.txt"
}

all_stats = {}
for model, file in RESULT_FILES.items():
    print("-" * 10)
    print(f"Processing {model}")
    data_path = RESULT_DIR + file
    stat_file_path = data_path[:-4] + "_stat.txt"
    all_stats[model] = stats = {}

    df = pd.read_csv(
        data_path, 
        delimiter="\t", 
        usecols=[1, 3, 4, 5, 9, 10], 
        names=["group", "pred", "acc", "score", "is_top", "in_top_3"], 
        dtype={
            "group": "int16", 
            "pred": "int16",
            "acc": "float64", 
            "score": "float64", 
            "is_top": "bool",            
            "in_top_3": "bool"           
        },
        true_values=["T"],
        false_values=["F"],
        decimal=",",
        header=None)

    # print(df.head())

    f1 = f1_score(df["group"], df["pred"], average="macro")
    stats["F1"] = f1
    print(f"F1 macro = {f1:.3f}")

    top_1 = df["is_top"].value_counts(normalize=True)[True]
    stats["Top-1"] = top_1
    print(f"Top-1 = {top_1:.3f}")

    top_3 = df["in_top_3"].value_counts(normalize=True)[True]
    stats["Top-3"] = top_3
    print(f"Top-3 = {top_3:.3f}")

    correct = df["in_top_3"].to_numpy()
    confidence = df["acc"].to_numpy()
    res = bootstrap_metrics(correct, confidence, threshold=TOP_3_THRESHOLD)
    stats["AURC"] = res[0]
    stats["Coverage"] = res[1]
    print(f"AURC = {res[0][0]:.3f}  (95% CI [{res[0][1]:.3f}, {res[0][2]:.3f}])")
    print(f"Coverage = {res[1][0]:.3f}  (95% CI [{res[1][1]:.3f}, {res[1][2]:.3f}])")
    print(f"Precision = {res[2][0]:.3f}  (95% CI [{res[2][1]:.3f}, {res[2][2]:.3f}])")

    # Check
    # top_3_precision = df[df["acc"] >= TOP_3_THRESHOLD]["in_top_3"].value_counts(normalize=True)[True]
    # print(f"Precision = {top_3_precision:.3f}")

    df_stat = df.groupby("group", as_index=False)["in_top_3"].agg(
        n="count",
        in_top_3="sum",
        acc="mean",
    )
    # print(df_stat.head())

    df_stat.to_csv(
        stat_file_path, 
        index=False, 
        header=["Group", "# of samples", "# in top-3", "Mean conf."], 
        sep="\t", 
        float_format="%.4f",
        decimal=",",
        encoding="utf-8")

# print(all_stats)