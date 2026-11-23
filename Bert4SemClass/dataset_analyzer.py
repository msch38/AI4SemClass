from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt


DO_PLOT = False
DICTIONARY = "pfwb"
DATA_DIR = f"data/input/{DICTIONARY}"


splits = {"train", "test", "val"}
names = [f"{DICTIONARY}_unique_pairs.txt"]
for s in splits:
    names.append(f"data_{DICTIONARY}_{s}.txt")

for name in names:
    print("-" * 20)
    print(f"{name}")
    
    data_path = f"{DATA_DIR}/{name}"
    df = pd.read_csv(
        data_path, 
        delimiter="\t", 
        names=["sense", "group"], 
        dtype={
            "sense": "str",
            "group": "int16"
        },
        header=None)

    result = defaultdict(dict)
    n_words = df["sense"].astype(str).str.replace(r"[^\w\s]", "", regex=True).str.split().str.len()

    for group, counts in n_words.groupby(df["group"]).value_counts().items():
        group, wc = group  # (group, word_count) tuples
        result[group][wc] = counts

    print(f"Groups in dataset: {len(result)}")

    # sort each inner dict by word-count key
    result = {g: dict(sorted(inner.items())) for g, inner in result.items()}

    all_keys = [k for inner in result.values() for k in inner]
    min_key, max_key = min(all_keys), max(all_keys)

    print(f"Min / Max word count: {min_key, max_key}")  # overall min / max 

    overall = {}
    for inner in result.values():
        for word_count, occurrences in inner.items():
            overall[word_count] = overall.get(word_count, 0) + occurrences

    overall = dict(sorted(overall.items()))
    print(f"Over all counts: {overall}")

    if DO_PLOT:
        fig, ax = plt.subplots(figsize=(10, 4))
        bars = ax.bar(overall.keys(), overall.values())
        ax.margins(y=0.15)
        ax.bar_label(bars, padding=3)
        ax.set_xlabel("Words per definition")
        ax.set_ylabel("Frequency")
        ax.set_title("Sense Definitions")
        ax.set_xticks(range(min(overall), max(overall) + 1))
        fig.tight_layout()
        plt.show()