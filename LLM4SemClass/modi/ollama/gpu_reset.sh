#!/usr/bin/env bash

# Setzt die GPU zurück, indem alle Prozesse, die "ollama" verwenden, beendet werden.
nvidia-smi | grep "ollama" | awk '{ print $5 }' | sudo xargs -n1 kill -9 &> /dev/null