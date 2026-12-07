"""Splits into train, test, validation data.

To be used with preprocessed data (invalid char removed, duplicates removed etc.).

Stratification by sample frequency per group.

The split sets are saved in CSV files (tab-separated).

Limitation: Test and validation set are the built by partitioning the 
remaining samples in two halves after separating the training set. 

For options see _argparse_datasplitter_.py

"""

import pandas as pd
import os
from _argparse_datasplitter_ import args

df = pd.read_csv(
    os.path.join(args.data_dir, args.target, f"{args.target}_unique_pairs.txt"),
    names=["Bedeutung", "Label"],
    dtype={"Bedeutung": str, "Label": int},
    sep=args.sep,
    header=None
)

train_rows = []
val_rows = []
test_rows = []

grouped = df.groupby("Label")
samples_in_group = {}

for label, df_group in grouped:
    samples_in_group[label] = len(df_group)
    if args.exclude_main_groups and label % 1000 == 0:
        continue  # Exclude main groups
    if len(df_group) <= args.keep_in_training:
        train_rows.append(df_group)  # keep all rare samples in training
    else:
        # Sample train data with given seed to make sampling reproducible.
        train = df_group.sample(frac=args.train_split, random_state=42)
        train_rows.append(train)
        # Rest of samples for test and validation
        rest = df_group.drop(train.index)
        rest_shuffled = rest.sample(frac=1, random_state=42)
        if args.val_data:  # Split rest in halves for test and validation.
            half = len(rest_shuffled) // 2
            sample1 = rest_shuffled.iloc[:half]
            sample2 = rest_shuffled.iloc[half:]
            if len(df_group) >= args.min_for_validation:
                val_rows.append(sample1)
            else:
                test_rows.append(sample1)
            test_rows.append(sample2)
        else:  # No validation data requested
            test_rows.append(rest_shuffled)

train_df = pd.concat(train_rows).reset_index(drop=True)
test_df = pd.concat(test_rows).reset_index(drop=True)
train_df.to_csv(os.path.join(args.data_dir, args.target, f"data_{args.target}_train.txt"), index=False, header=False, sep="\t", encoding="utf-8")
test_df.to_csv(os.path.join(args.data_dir, args.target, f"data_{args.target}_test.txt"), index=False, header=False, sep="\t", encoding="utf-8")

if args.meta_data:
    with open(os.path.join(args.data_dir, args.target, f"data_{args.target}_info.txt"), encoding="utf-8", mode="wt") as file:
        for group, size in samples_in_group.items():
            file.write(f"{group}\t{size}\n")

if args.val_data:
    val_df = pd.concat(val_rows).reset_index(drop=True)
    val_df.to_csv(os.path.join(args.data_dir, args.target, f"data_{args.target}_val.txt"), index=False, header=False, sep="\t", encoding="utf-8")
