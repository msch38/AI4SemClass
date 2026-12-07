import os
import sys
import argparse
from  anthropic import Anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, "..", "..", ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *


def get_anthropic_results(file: str, split: bool = False) -> list:
    """
    Liest die Ergebnisse aus einer Anthropic-Datei und gibt sie als Liste zurück.
    :param file: Pfad zur Anthropic-Datei.
    :param split: Wenn True, wird die Antwort in Sätze aufgeteilt.
    :return: Liste der Ergebnisse, die entweder Sätze oder Zuordnungen enthalten.
    """
    
    results = []
    with open(file, mode="r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if line != "":
                # Opus 4 verweigert z. T. (ohne Fehlermeldung) die Ausgabe und enthält dann content:[]
                # quick-and-dirty Lösung:
                try:
                    _ = json.loads(line)['result']['message']['content'][0]['text']
                except:
                    _ = ""
                    pass
                if not split:
                    results.append(_)
                else:
                    results.append(regex_split_mapping.split(_))
    return results


def create_anthropic_batch(batch_file: str, requests: list):
    """
    Erstellt einen Batch-Job für die Anthropic API.
    :param batch_file: Pfad zur Batch-Datei, die die Anfragen enthält.
    :param requests: Liste von Anfragen, die an die API gesendet werden sollen.
    :return: Batch-Job-Objekt.
    """

    # Speichert die Batch-Datei lokal
    store_local_batchfile(batch_file, requests)
    
    # Client für die Anthropic API
    client = Anthropic(api_key=api_key_anthropic)

    # Erstellen und Absenden des Batch-Jobs
    batch_job = client.messages.batches.create(
        requests=requests
    )
    
    # Umbenennung der Batch-Datei, um den Job zu kennzeichnen
    os.rename(batch_file, batch_file.replace("%s.jsonl" % datum, "%s.jsonl" % batch_job.id.replace("/", "_")))

    return batch_job
