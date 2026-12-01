import os
import sys
import argparse
from mistralai import Mistral

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts  
project_dir = os.path.realpath(os.path.join(cwd, "..", "..", ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *


def get_mistral_results(file: str, split: bool = False) -> list:
    """
    Liest die Ergebnisse aus einer Mistral-Datei und gibt sie als Liste zurück.
    :param file: Pfad zur Mistral-Datei.
    :param split: Wenn True, wird die Antwort in Sätze aufgeteilt.
    :return: Liste der Ergebnisse, die entweder Sätze oder Zuordnungen enthalten.
    """

    results = []
    lines = read_file(file).split("\n")
    for line in lines:
        line = line.strip()
        if line != "":
            result = json.loads(line)
            _ = result["response"]["body"]["choices"][0]["message"]["content"].strip()
            if not split:
                results.append(_)
            else:
                results.append(regex_split_mapping.split(_))
    return results


def create_mistral_batch(batch_file: str, requests: list, file_name: str, model: str, endpoint: str):
    """
    Erstellt einen Batch-Job für die Mistral API.
    :param batch_file: Pfad zur Batch-Datei, die die Anfragen enthält.
    :param requests: Liste von Anfragen, die an die API gesendet werden sollen.
    :param file_name: Name der Batch-Datei.
    :param model: Modellname für die Batch-Anfragen.
    :param endpoint: Endpunkt für die Batch-Anfragen.
    :return: Batch-Job-Objekt.
    """
    
    # Speichert die Batch-Datei lokal
    store_local_batchfile(batch_file, requests)

    # Client für die Mistral API
    client = Mistral(api_key=api_key_mistralai)
    
    # lädt die Batch-Datei hoch
    uploaded_file = client.files.upload(
        file={
            "file_name": file_name,
            "content": open(batch_file, "rb")
        },
        purpose="batch"
    )

    # Erstellen und Absenden des Batch-Jobs
    batch_job = client.batch.jobs.create(
        input_files=[uploaded_file.id],
        model=model,
        endpoint=endpoint,
    )

    # Umbenennung der Batch-Datei, um den Job zu kennzeichnen
    os.rename(batch_file, batch_file.replace("%s.jsonl" % datum, "%s.jsonl" % batch_job.id.replace("/", "_")))

    return batch_job
