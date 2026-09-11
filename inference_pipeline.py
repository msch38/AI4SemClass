"""Pipeline for inference using a Senctence Transformer model.

Use protoypes with cosine similarity. 
Prototypes can be loaded from a file or are built if not existing.
Prototypes re-building can be enforced.

For configuration options see _argparse_train_.py

Authors:
    Wolfgang Funk <wofunk@web.de>

"""

import time
import pickle

from sentence_transformers import SentenceTransformer

from tqdm import tqdm

from similarity_checker import SimilarityChecker
import data_loader as loader
from dataset_sampler import DatasetSampler

from _argparse_inference_ import args

enforce_proto_rebuild = int(args.enforce_proto_rebuild)

print(f"Loading sentence transformer {args.inference_model_path} ...")
model = SentenceTransformer(args.inference_model_path)
print("... ready")
print("Model:", model)

print(f"Loading categories from {args.categories_path} ...")
categories = loader.load_categories(args.categories_path)

print(f"Loading test data from {args.test_data_path} ...")
test_data = loader.load_data(args.test_data_path, filter=lambda cat: cat in categories)

sim_checker = SimilarityChecker(model, categories)
if not enforce_proto_rebuild:
    try:
        with open(args.proto_path, "rb") as f:
            print(f"Loading prototypes from {args.proto_path}")
            prototypes = pickle.load(f)
            print("... loaded")
    except FileNotFoundError as exc:
        enforce_proto_rebuild = 1

if enforce_proto_rebuild:
    print(f"Building prototypes from {args.proto_data_path}")
    start = time.perf_counter()
    proto_data = loader.load_data(args.proto_data_path, filter=lambda cat: cat in categories)
    sampler = DatasetSampler(proto_data)
    examples = sampler.get_texts_by_category()
    prototypes = sim_checker.build_prototypes(examples)
    with open(args.proto_path, "wb") as f:
        pickle.dump(prototypes, f)
    end = time.perf_counter()
    print(f"Prototypes saved to {args.proto_path}")
    print(f"Building took {end - start:.1f} seconds")

if not args.build_proto_only:
    print("Classifying test data ...")
    with open(args.result_data_path, encoding="utf-8", mode="wt") as outfile:
        for group, sample in tqdm(test_data):
            top_results = sim_checker.proto_classify(sample, prototypes, top_k=50)
            winner_group = top_results[0][0]
            winner_similarity = f"{top_results[0][1]:.4f}".replace(".", ",")
            winner_denotation = categories[winner_group]
            top_10_categories = [str(item[0]) for item in top_results[:10]]
            top_10_denotations = [categories[item[0]] for item in top_results[:10]]
            in_top_3 = "T" if group in [item[0] for item in top_results[:3]] else "F"
            in_top_5 = "T" if group in [item[0] for item in top_results[:5]] else "F"
            in_top_10 = "T" if group in [item[0] for item in top_results[:10]] else "F"
            in_top_20 = "T" if group in [item[0] for item in top_results[:20]] else "F"
            in_top_50 = "T" if group in [item[0] for item in top_results[:50]] else "F"
            output = (
                f"{sample}\t{group}\t{categories[group]}\t"
                f"{winner_group}\t{winner_similarity}\t{winner_denotation}\t"
                f"{in_top_3}\t{in_top_5}\t{in_top_10}\t{in_top_20}\t{in_top_50}\t"
                f"{'\t'.join(top_10_categories)}\t"
                f"{'\t'.join(top_10_denotations)}"
            )
            outfile.write(output + "\n")
    print(f"Results written to {args.result_data_path}")
