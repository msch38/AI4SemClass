#!/usr/bin/env bash

CWD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$CWD/.." || return

echo -e "\nRichte die virtuelle Umgebung für Python ein..." && \
  python3 -m venv ./venv && . ./venv/bin/activate && \
  echo -e "Installiere Python-Bibliotheken..." && \
  pip3 install -r "$CWD/requirements.txt" && \

[[ ! -f __keysprod__.py ]] && cp __keysdev__.py __keysprod__.py

echo -e "\n\n1) Bitte tragen Sie Ihre API-Keys für die jeweiligen Dienste (OpenAI, MistralAI, etc.) in die Datei '__keysprod__.py' ein."
echo "2) Für eine lokale Nutzung mittels Ollama, installieren Sie dieses und laden Sie anschließend die gewünschten Modelle via 'ollama pull ...' herunter."
echo "   Weitere Infos zu Ollama finden Sie unter https://ollama.com"
