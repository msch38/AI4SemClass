from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt


DO_PLOT = False

data_path = "data/input/taxonomie/post/sachgruppen_bearbeitet.txt"

df = pd.read_csv(
    data_path, 
    delimiter="\t", 
    names=["group", "sense"], 
    dtype={
        "group": "int16",
        "sense": "str",
    },
    header=None)

result = defaultdict(dict)
n_words = df["sense"].astype(str).str.replace(r"[^\w\s]", "", regex=True).str.split().str.len()

for group, counts in n_words.groupby(df["group"]).value_counts().items():
    group, wc = group  # (group, word_count) tuples
    result[group][wc] = counts

# sort each inner dict by word-count key
result = {g: dict(sorted(inner.items())) for g, inner in result.items()}

all_keys = [k for inner in result.values() for k in inner]
min_key, max_key = min(all_keys), max(all_keys)

print(min_key, max_key)

overall = {}
for inner in result.values():
    for word_count, occurrences in inner.items():
        overall[word_count] = overall.get(word_count, 0) + occurrences

overall = dict(sorted(overall.items()))
print(overall)
print(sum(overall.values()))  # number of groups

if DO_PLOT:
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(overall.keys(), overall.values())
    ax.margins(y=0.15)
    ax.bar_label(bars, padding=3)
    ax.set_xlabel("Words per description")
    ax.set_ylabel("Frequency")
    ax.set_title("Taxonomy: Group Descriptions")
    ax.set_xticks(range(min(overall), max(overall) + 1))
    fig.tight_layout()
    plt.show()    