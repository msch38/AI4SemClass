#!/usr/bin/env bash

cd .. && \
  python3 -m venv ./venv && \
  . ./venv/bin/activate
  pip install -r "__install__/requirements.txt"
