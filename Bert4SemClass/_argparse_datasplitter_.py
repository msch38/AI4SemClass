from __init__ import *
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("target", type=str)

parser.add_argument("--data-dir", type=str, default=os.path.join(cwd, "data", "input"))
parser.add_argument("--val-data", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--meta-data", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--exclude-main-groups", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--sep", default="\t")
parser.add_argument("--train-split", type=float, default=0.8)
parser.add_argument("--keep-in-training", type=int, default=5, help="Groups with less samples are kept in training.")
parser.add_argument("--min-for-validation", type=int, default=60, help="Groups with less samples are kept in test.")

args = parser.parse_args()
