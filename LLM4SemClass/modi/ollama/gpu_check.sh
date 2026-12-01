#!/usr/bin/env bash

# Überprüft den Status der GPU und gibt die Ausgabe von nvidia-smi aus.

RUN_ONCE="$1"
if [[ "$RUN_ONCE" == "" ]]; then
  watch -n 1 -t 'bash -c nvidia-smi; echo "\n\n\t(press CTRL C to exit)"'
else
  nvidia-smi
fi