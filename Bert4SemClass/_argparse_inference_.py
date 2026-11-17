from __init__ import *
import argparse
import os

parser = argparse.ArgumentParser()

parser.add_argument("inference_model_path", type=str)

# Data
parser.add_argument("--test-dictionary", default="pfwb")
parser.add_argument("--proto-dictionary", default="pfwb")
parser.add_argument("--calibration-dictionary", default="pfwb")
parser.add_argument("--enforce-proto-rebuild", action="store_true", default=False)
parser.add_argument("--enforce-calibration-rebuild", action="store_true", default=False)
parser.add_argument("--build-proto-only", action="store_true", default=False)
parser.add_argument("--categories-path", type=str, 
                    default=os.path.join(cwd, "data", "input", "taxonomie", "post", "sachgruppen_bearbeitet.txt"))

args = parser.parse_args()

model_path = args.inference_model_path
# Strip off trailing path separator, if any (os.path.split returns empty tail otherwise).
if model_path[-1] == os.sep:
    model_path = model_path[:-1]
model_name = os.path.split(model_path)[-1]

args.test_data_path = os.path.join(cwd, "data", "input", args.test_dictionary, f"data_{args.test_dictionary}_test.txt")
args.result_data_path = os.path.join(cwd, "data", "output", "results", f"{model_name}_{args.test_dictionary}_{args.calibration_dictionary}.txt")
args.proto_path = os.path.join(cwd, "data", "output", "protos", f"{model_name}_protos.pkl")
args.proto_data_path = os.path.join(cwd, "data", "input", args.proto_dictionary, f"data_{args.proto_dictionary}_train.txt")
args.predictor_path = os.path.join(cwd, "data", "output", "protos", f"{model_name}_{args.calibration_dictionary}_predictor.pkl")
args.calibration_data_path = os.path.join(cwd, "data", "input", args.calibration_dictionary, f"data_{args.calibration_dictionary}_val.txt")
