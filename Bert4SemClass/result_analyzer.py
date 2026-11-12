import pandas as pd


data_path = "data/output/results/uniwue-big_pfwb_mnr_3e_64b_256d_pfwb.txt"
stat_file_path = data_path[:-4] + "_stat.txt"

df = pd.read_csv(
    data_path, 
    delimiter="\t", 
    usecols=[1, 4, 5, 9, 10], 
    names=["group", "acc", "score", "is_top", "in_top_3"], 
    dtype={"group": "int16", "acc": "float64", "score": "float64", "is_top": "bool", "in_top_3": "bool"},
    true_values=["T"],
    false_values=["F"],
    decimal=",",
    header=None)

# print(df.head())

df_stat = df.groupby("group", as_index=False)["in_top_3"].agg(
    n="count",
    in_top_3="sum",
    acc="mean",
)

print(df_stat.head())
df_stat.to_csv(
    stat_file_path, 
    index=False, 
    header=False, 
    sep="\t", 
    float_format="%.4f",
    decimal=",",
    encoding="utf-8")