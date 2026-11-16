from collections import defaultdict


data_path = "data/input/pfwb/pfwb_unique_pairs.txt"
stat_file_path = data_path[:-4] + "_stat.txt"

word_counts = defaultdict(set)
with open(data_path, "rt") as file:
    for line in file:
        line = line.strip()
        sense, group = line.split("\t")
        group = int(group)
        count = len(sense.replace(",", "").split())
        word_counts[group].add(count)

# print(word_counts)

all_counts = set()
with open(stat_file_path, "wt") as outfile:
    for group, counts in word_counts.items():
        all_counts = all_counts.union(counts)
        group_counts = "\t".join([str(c) for c in counts])
        line = f"{group}\t{group_counts}\n"
        outfile.write(line)

print(all_counts)