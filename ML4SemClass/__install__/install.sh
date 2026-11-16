#!/usr/bin/env bash

[[ "$(pwd)" =~ __install__ ]] && cd ..

python3 -m venv ./venv && \
  . ./venv/bin/activate
  pip install -r "__install__/requirements.txt"