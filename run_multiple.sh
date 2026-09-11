#!/usr/bin/env bash

CWD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# falls virtuelle Umgebung nicht aktiviert wurde, aktivieren
[[ ! "$(pip -V)" == "$CWD/venv/*" ]] && . ./venv/bin/activate

declare -A MODELS

MODELS["nomic-ai/nomic-embed-text-v1.5"]="nomic"
MODELS+=(
  ["SHIPAI-IKIM/miracle-german"]="shipai" \
  ["intfloat/multilingual-e5-large"]="shipai" \
  ["intfloat/multilingual-e5-large"]="intfloat_e5large" \
  ["intfloat/multilingual-e5-large-instruct"]="intfloat_e5large-instr" \
  ["aari1995/German_Semantic_V3"]="aari_V3" \
  ["aari1995/German_Semantic_V3b"]="aari_V3b" \
  ["ImranzamanML/German_Semantic_V3b_Optimised"]="mmranzamanml" \
  ["PM-AI/bi-encoder_msmarco_bert-base_german"]="pmai" \
  ["akot/german-semantic-bmf-matryoshka-512-10epochs"]="akot" \
  ["mayflowergmbh/smollm3-3b-german-embed"]="mayflower" \
  ["xstraven/parlbert-german-search-v3"]="xstraven" \
  ["ferrisS/german-multilingual-e5-small"]="feriss" \
  ["kaixkhazaki/e5-base-german-sentence-similarity"]="kaixkhazaki"
#  [""]=""
)

for MODEL in "${!MODELS[@]}"; do
  python train_pipeline.py --base-model "$MODEL" --model-tag "${MODELS[${MODEL}]}"
done

# Venv verlassen
#deactivate

# Modelle zum Testen
#   intfloat/multilingual-e5-large
#       davon abgeleitet: https://huggingface.co/SHIPAI-IKIM/miracle-german
#   intfloat/multilingual-e5-large-instruct
#   bge-m3
#   jina-embeddings-v3
#   nomic-embed-text-v1.5
#   gte-multilingual-base