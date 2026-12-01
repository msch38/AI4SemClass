import os
import sys
import argparse


def get_model(f: str) -> str | None:
    """Extrahiert das Modell aus dem Dateinamen oder dem Inhalt der Datei.
    :param f: Pfad zur Datei.
    :return: Modellname als String oder None, wenn nicht gefunden.
    """
    
    if "ollama" in file:
        match = re.match(r'^([^_]+)', os.path.basename(file))
    else:
        match = re.search(r'"model(?:Version)?":\s*"([^"]+)"', read_file(f))
    if match is not None:
        return match.group(1).strip()
    else:
        return None

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *

from modi.batch.mistralai.__local_init__ import get_mistral_results
from modi.batch.google.__local_init__ import get_google_results
from modi.batch.anthropic.__local_init__ import get_anthropic_results
from modi.batch.openai.__local_init__ import get_openai_results
from modi.ollama.__local_init__ import get_ollama_results

parser = argparse.ArgumentParser(description="")
parser.add_argument('folder-or-file', type=str)
parser.add_argument('--bedeutungen', default="", type=str)
parser.add_argument('--goldstandard', default="", type=str)
parser.add_argument('--ollama-key', default="mappings", type=str, choices=['both', 'sentences', 'mappings'])
args = vars(parser.parse_args())

goldstandard = get_evaluation(args["goldstandard"])
bedeutungen = get_bedeutungen(args['bedeutungen'])

# Liste der Dateien, die verarbeitet werden sollen
files = []
folder_or_file = args["folder-or-file"]
if os.path.isdir(folder_or_file):
    for root, dirs, _ in os.walk(folder_or_file):
        for file in _:
            if file.endswith(".jsonl"):
                files.append(os.path.join(root, file))
else:
    files = [folder_or_file]

# Verarbeite jede Datei, abhängig vom Modell, und gebe die Ergebnisse aus
for file in files:
    results, model = None, get_model(file)    
    if "ollama" in file:
        results = get_ollama_results(file, args['ollama_key'])
    elif "mistral" in file:
        results = get_mistral_results(file, True)
    elif "google" in file:
        results = get_google_results(file, True)
    elif "anthropic" in file:
        results = get_anthropic_results(file, True)
    elif "openai" in file:
        results = get_openai_results(file, True)
    if results:
        print("\n==================================================================\n")
        print("Ergebnisse für %s:\n\n" % file)
        if model is not None:
            print("Model: %s" % model)
        analyse(results, bedeutungen, goldstandard)
        print("")
