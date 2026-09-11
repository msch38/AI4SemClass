from __init__ import *
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--data-dir", type=str, default=os.path.join(cwd, "data", "input"))
parser.add_argument("--val-data", action="store_true", default=False)
parser.add_argument("--meta-data", action="store_true", default=True)
parser.add_argument("--exclude-main-groups", action="store_false", default=True)
parser.add_argument("--target", default="dibswbf")
parser.add_argument("--sep", default=";")
parser.add_argument("--train-split", type=float, default=0.8)

args = parser.parse_args()