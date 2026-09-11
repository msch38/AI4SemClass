#!/usr/bin/env bash

CWD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# falls virtuelle Umgebung nicht aktiviert wurde, aktivieren
[[ ! "$(pip -V)" == "$CWD/venv/*" ]] && . ./venv/bin/activate

declare -A MODELS

MODELS["aari_dibswbf_mnr_3e_64b_256d"]="aari_V2"
MODELS+=(
  ["aari_V3b_dibswbf_mnr_3e_64b_256d"]="aari_V3"
  ["aari_V3_dibswbf_mnr_3e_64b_256d"]="aari_V3b"
  ["akot_dibswbf_mnr_3e_64b_256d"]="akot"
  ["ferriss_dibswbf_mnr_3e_64b_256d"]="feriss"
  ["ImranzamanML_dibswbf_mnr_3e_64b_256d"]="imranzamanml"
  ["intfloat_e5large_dibswbf_mnr_3e_64b_256d"]="infloat_e5large"
  ["kaixkhazaki_dibswbf_mnr_3e_64b_256d"]="kaixkhazaki"
  ["nomic_dibswbf_mnr_3e_64b_256d"]="nomic"
  ["pmai_dibswbf_mnr_3e_64b_256d"]="pmai"
  ["xstraven_dibswbf_mnr_3e_64b_256d"]="xstraven"
)

echo -e "\n"
BASE_PATH="data/output/models"
for MODEL in "${!MODELS[@]}"; do
  python inference_pipeline.py --inference-model-path "$BASE_PATH/$MODEL" --model-tag "${MODELS[${MODEL}]}"
  echo -e"\n"
done
