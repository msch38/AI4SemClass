from __init__ import *
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--inference-model-path", type=str, default="")
parser.add_argument("--model-tag", type=str, default="aari", help="Short name for the chosen model")

# Data
parser.add_argument("--test-dictionary", default="pfwb1000")
parser.add_argument("--proto-dictionary", default="dibswbf")
parser.add_argument("--enforce-proto-rebuild", type=int, choices=[0, 1], default=0)
parser.add_argument("--build-proto-only", action="store_true", default=False)
parser.add_argument("--categories-path", type=str, default=os.path.join(cwd, "data", "input", "taxonomie", "post", "sachgruppen_bearbeitet.txt"))

args = parser.parse_args()

args.inference_model_path = args.inference_model_path if args.inference_model_path else os.path.join(cwd, "data", "output", "models", f"{args.model_tag}")
if not os.path.isdir(args.inference_model_path):
    os.mkdir(args.inference_model_path)

args.test_data_path = os.path.join(cwd, "data", "input", "evaluation", f"data_{args.test_dictionary}_test.txt")
args.result_data_path = os.path.join(cwd, "data", "output", "results", f"{args.model_tag}_{args.test_dictionary}.txt")
args.proto_path = os.path.join(cwd, "data", "output", "protos", f"{args.model_tag}_protos.pkl")
args.proto_data_path = os.path.join(cwd, "data", "input", args.proto_dictionary, f"data_{args.proto_dictionary}_train.txt")
