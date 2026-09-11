from __init__ import *
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--base-model", type=str, default="aari1995/German_Semantic_STS_V2", help="Base model path from HuggingFace")
parser.add_argument("--model-tag", type=str, default="aari", help="Short name for the chosen model")

# Train
parser.add_argument("--num-epochs", type=int, default=3, help="Number of epochs")
parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
parser.add_argument("--lr-scheduler", type=str, default="linear", help="Learning rate scheduler")
parser.add_argument("--warmup-steps", type=int, default=1000, help="Number of warmup steps")
parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
parser.add_argument("--max-num-pairs-per-cat", type=int, default=0, help="Maximum number of pairs to train per category")
parser.add_argument("--embed-dim", type=int, default=256, help="Embedding dimension")
parser.add_argument("--matryoshka-dim", type=int, default=0, help="")
parser.add_argument("--loss", type=str, default="MultipleNegativesRankingLoss", help="Loss function")
parser.add_argument("--loss-label", type=str, default="mnr", help="Short name for the chosen loss function")

# Data
parser.add_argument("--train-dictionary", type=str, default="dibswbf", help="Dictionary to train with; must fit the file names in data/input/{}/data_{}_test.txt")
parser.add_argument("--categories-path", type=str, default=os.path.join(cwd, "data", "input", "taxonomie", "post", "sachgruppen_bearbeitet.txt"), help="Path to categories file")
parser.add_argument("--trainer-output-path", type=str, default=os.path.join(cwd, "data", "output", "trainer_output"), help="Path to output directory")
parser.add_argument("--download-path", type=str, default=os.path.join(cwd, "data", "downloads"), help="Path to download directory")

# Evaluate
parser.add_argument("--evaluate", action="store_true", default=False, help="Evaluate against goldstandard after training?")

args = parser.parse_args()

args.trained_model = (
    f"{args.model_tag}_{args.train_dictionary}_{args.loss_label}_"
    f"{args.num_epochs}e_{args.batch_size}b_{args.embed_dim}d"
)

args.train_data_path = os.path.join(cwd, "data", "input", args.train_dictionary, f"data_{args.train_dictionary}_train.txt")
args.trained_model_path = os.path.join(cwd, "data", "output", "models", args.trained_model)