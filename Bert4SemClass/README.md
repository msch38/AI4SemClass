# Subject Group Inference Using BERT Models

BERT-based encoder models are used to classify sense definitions in a dialect dictionary into predefined categories.

To this end, a pretrained base model of type BERT or one of its variants is further trained on data from dialect dictionaries (referred to below as *fine-tuning*). The fine-tuned model is used for subject group inference; it is referred to below as the *inference model*.

The inference is prototype-based. For every trained subject group, the inference model computes an embedding for each example from the training data. The mean of these embeddings yields the prototype for that subject group, which is assumed to be representative of the group. Using isotonic regression, a calibration of the top score with respect to accuracy is derived from the embeddings of the validation data.

The inference model computes the embedding for an unknown example and compares it with all prototypes. The results are sorted by similarity, thereby determining the most similar prototypes (and thus the best-matching subject groups). Cosine similarity is used as the similarity measure between embeddings and prototypes. Via the calibration curve of the top score, an estimate can be given of the probability that the correct subject group lies within the top 3.

Advantages of the method:

- Numerous open pretrained base models are available on Hugging Face.
- With the Sentence Transformers library, a mature library with a high-level Python API can be used.
- Fine-tuning of the base models can be done with an inexpensive mid-range GPU. Therefore, an additional or repeated fine-tuning is possible at any time.
- The inference models can be installed and operated locally.
- Inference requires only little computing power: The prototypes are computed once per inference model and stored persistently. The inference itself consists of computing the embedding for the unknown example and the cosine similarity with the prototypes. These computations can be performed on a CPU.

## Installation

Installation of the required additional libraries (cf. setup.sh/setup.p1s):

```bash
pip install -r requirements.txt
```

Python >= 3.12 is required.

The following environment was used in our tests:

- WSL with Ubuntu 24.04.4 LTS on Windows 11 Pro 25H (Build: 26200.8655).
- NVIDIA driver on Windows: 596.72.
- Graphics card for CUDA support: Nvidia Quadro RTX 5000
- Python 3.12.3

Depending on the version, PyTorch requires a certain minimum version of the NVIDIA driver for CUDA support. If necessary, a more recent version must be installed.

## Training

All models that can be used together with the [Sentence Transformers library](https://sbert.net/index.html) can be fine-tuned. Configuration is done via the command line. The arguments and their default values are defined in `_argparse_train.py`. Frequently used arguments are:

- `--model-tag` assigns the short name `model_tag` to the fine-tuned model.
- `--base_model` specifies which base model is trained (Hugging Face model name).
- `--train-dictionary` defines the data basis and thereby implicitly also the paths for reading the training data. See the default definitions in `_argparse_train.py`.
- `--download-path` specifies where the base model is stored or is to be stored. The base model is automatically downloaded from Hugging Face if it is not yet present.

Example invocation using the data basis `pfwb`, i.e., the Pfälzisches Wörterbuch:

```
python train_pipeline.py --base-model aari1995/German_Semantic_STS_V2 \ 
--model-tag aari-v2 --download-path "/home/user/.cache/huggingface/hub" \
--train-dictionary "pfwb"
```

The original model is loaded from `download-path` and fetched from Hugging Face and stored in `download_path` if not already present. The finetuned model is stored in `/data/output/models` in a subdirectory matching our naming convention (see `_argparse_train_.py` for reference).

The input for training and testing is expected to be text files in which each line contains the text and the subject group number separated by a tab character. The mapping between subject group numbers and the textual description of the subject group is stored in a separate file.

Models pretrained exclusively on German data proved to be better suited in our tests than multilingual models. Examples of German-pretrained models from Hugging Face:

- aari1995/German_Semantic_STS_V2
- LSX-UniWue/ModernGBERT_134M
- LSX-UniWue/ModernGBERT_1B
- GottBERT/GottBERT_filtered_base_last

The larger BERT models (BERT Large architecture and successors with embedding size 1024 and above) delivered better results in our evaluations than models with the BERT Base architecture (embedding size 768). Moreover, for our corpora, training with an additional dense layer of dimension 256 (default) proved advantageous. Larger embeddings did not yield higher accuracy.

## Inference

All models usable together with the [Sentence Transformers library](https://sbert.net/index.html) can be used for inference. Configuration is done via the command line. The arguments and their default values are defined in `_argparse_inference_.py`. Frequently used arguments are:

- The path to the model **must** be given as the first argument (cf. [Training](#training)).
- `--test-dictionary` defines the data basis and thereby implicitly also the paths for reading the test data for prototype computation, as well as the paths for saving and reading the computed prototypes and for writing the inference results. See the default definitions in `_argparse_inference.py`. **Caution**: Subdirectories are **not** created automatically.
- `enforce_proto_rebuild`: If set, the prototypes and the calibration data for computing the probabilities (see below) are recomputed even if they already exist (otherwise they are loaded and not recomputed).

Example invocation:

```
python inference_pipeline.py data/output/models/aari-v2_pfwb_mnr_3e_64b_256d \
--test-dictionary "pfwb"
```

According to our naming convention we  use a finetuned model derived from aari1995/German_Semantic_STS_V2  (cf. [Training](#training)) trained with the pfwb dataset with MultipleNegativesRankingLoss for 3 epochs with batch size 64 and a dense layer with dimension 256.

Inference with precomputed prototypes can be run on a CPU: in the test, approx. 8 classifications per second (with persistence to a text file). Tested configuration: Lenovo P14 with AMD Ryzen 7 Pro 7840U, Python 3.13.14, Sentence-Transformers 5.6.0, model: aari-v2_pfwb_mnr_3e_64b_256d.

### Output Format

The inference results are written to a CSV file (column separator: tab), one row per examined example. Row format (cf. `inference_pipeline.py`):

| Columns | Content                                                      |
| ------- | ------------------------------------------------------------ |
| 1       | Sense definition (sample)                                    |
| 2       | Subject group number (sample)                                |
| 3       | Subject group description (sample)                           |
| 4       | Subject group number (inference)                             |
| 5       | Accuracy computed from the score (0 <= p <= 1)               |
| 6       | Top score of the inference                                   |
| 7       | Second-best score                                            |
| 8       | Third-best score                                             |
| 9       | Description of the subject group (inference)                 |
| 10      | Inference matches the reference (**T**rue / **F**alse)       |
| 11      | Reference subject group within the top 3 of the inference (**T**rue / **F**alse) |
| 12      | Reference subject group within the top 5                     |
| 13      | Reference subject group within the top 10                    |
| 14      | Reference subject group within the top 20                    |
| 15      | Reference subject group within the top 50                    |
| 16 - 25 | Top 10 subject groups (inference, descending score)          |
| 26 - 35 | Descriptions of the top 10                                   |

## Data

Under `./data/input/pfwb`, the repository contains the train/test/validation split (80/10/10) for the corpus of the *Pfälzisches Wörterbuch*, as well as the complete processed dataset. If needed, an adapted split can be generated from it.

The descriptions of the subject groups are located under `./data/input/taxonomie/post`

Inference results are provided in `./data/output/results` as raw .txt files (tab separated) and as formatted .ods files (Libre Office Calc). The latter contain macros for column formatting that can be disabled on file opening.

The scripts for dataset cleaning, splitting and analysis (metrics) are provided here, too. Please note that these are simple scripts with hardcoded paths and file names that match the directory structure provided here.
