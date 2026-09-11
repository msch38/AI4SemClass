"""Pipeline for finetuning a Sentence Transformer model.

Model is loaded from Hugging Face and cached in the default directory.
On Linux systems under ~/.cache/huggingface/hub/<model_name>

Any BERT /RoBERTa model from Hugging Face can be used, a mean pooling layer
is added automatically if not already present.

A linear dense layer can optionally be added to reduce the embedding dimension
(dimension 256 recommended for large BERT models with dimension 1024).
Followed by a normalization layer.

The model is trained with a custom Dataset provided by a DataSetSampler.

Train loss must be MultipleNegativesRankingLoss or one of its variants.

For configuration options see _arparse_train_.py

Authors:
    Wolfgang Funk <wofunk@web.de>

"""

import torch
import subprocess

from sentence_transformers import (
    SentenceTransformer, 
    SentenceTransformerTrainer, 
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import (
    losses,
    modules
)
from sentence_transformers.sentence_transformer.training_args import BatchSamplers

from dataset_sampler import DatasetSampler
import data_loader as loader
from _argparse_train_ import args, cwd
from shutil import rmtree

if torch.cuda.is_available():
    print("Current device:", torch.cuda.current_device())
    print("Device name:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
else:
    print("Running on CPU")
    print("Consider cancelling the job...without a GPU it will take ages!")


warmup_steps = int(args.warmup_steps)
learning_rate = float(args.learning_rate)
embed_dim = int(args.embed_dim)
batch_size = int(args.batch_size)
max_num_pairs_per_cat = int(args.max_num_pairs_per_cat)
loss = args.loss
loss_type = getattr(losses, loss)

# Load training data
print(f"Loading categories from {args.categories_path} ...")
categories = loader.load_categories(args.categories_path)
print(f"Loading training data from {args.train_data_path} ...")
data = loader.load_data(args.train_data_path, lambda cat: cat in categories)

# Train with anchor / positive text pairs dataset. Anchor is the category description.
sampler = DatasetSampler(data)
dataset = sampler.create_positive_cat_text_pairs_dataset(
    categories, 
    max_pairs_per_cat=max_num_pairs_per_cat
)
# Alternative: train with pairs of two positive texts.
# dataset = sampler.create_positive_text_pairs_dataset(max_pairs_per_cat=500)

# Load base model
print(f"Loading {args.base_model}")
model = SentenceTransformer(
    args.base_model,
    cache_folder=args.download_path,
    truncate_dim=args.matryoshka_dim if args.matryoshka_dim > 0 else None
)

print("Original Model:", model)

# Optionally add projection head (lower embedding dim compared to base model)
ori_embedding_dim = model.get_embedding_dimension()
print(f"Original embedding dimension: {ori_embedding_dim if ori_embedding_dim else 'not available'}")
if ori_embedding_dim and embed_dim < ori_embedding_dim:
    print(f"Dimension of projection head: {embed_dim}")
    dense = modules.Dense(
        in_features=ori_embedding_dim,
        out_features=embed_dim,
        activation_function=None  # or "torch.nn.Tanh()" for nonlinearity
    )
    model.add_module("projection", dense)
    # Normalization after projection
    norm = modules.Normalize()
    model.add_module("normalize", norm)

print("Model:", model)

train_loss = loss_type(model)

st_args= SentenceTransformerTrainingArguments(
    output_dir=args.trainer_output_path,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    num_train_epochs=args.num_epochs,
    warmup_steps=warmup_steps,
    lr_scheduler_type=args.lr_scheduler,
    learning_rate=learning_rate,
    dataloader_drop_last=False
)

st_args.set_dataloader(train_batch_size=batch_size)

print(f"Training bi-coder for {args.num_epochs} epochs with {args.loss} and batch size {batch_size}.")
print(f"{warmup_steps} warmup steps with scheduler '{args.lr_scheduler}' and learning rate {learning_rate:.1e}.")
print(f"Trained model will be saved to {args.trained_model_path}.")

trainer = SentenceTransformerTrainer(
    args=st_args,
    model=model,
    train_dataset=dataset,
    loss=train_loss
)
trainer.train()

model.save(args.trained_model_path)
print(f"Trained model saved to {args.trained_model_path}")
# print("Building prototypes")
# subprocess.run(
#     f"""cd "{cwd}" && \
#         if [ "$(pip -V)" != "*/venv/*" ]; then . ./venv/bin/activate; fi; \
#         python inference_pipeline.py --build-proto-only --inference-model-path "{args.trained_model_path}" --model-tag "{args.model_tag}""",
#     shell=True,
#     check=True
# )
# if args.evaluate:
#     print("Starting inference with params --inference-model-path %s and --model-tag %s --build-proto-only" % (args.trained_model_path, args.model_tag))
#     subprocess.run(
#         "cd %s && [[ ! \"$(pip -V)\" == \"/venv/*\" ]] && . ./venv/bin/activate ; python inference_pipeline.py --inference-model-path \"%s\" --model-tag \"%s\" ; deactivate" % (
#         cwd, args.trained_model_path, args.model_tag
#         )
#     )

try:
    rmtree(args.trainer_output_path)
except Exception as e:
    print(e)
    pass