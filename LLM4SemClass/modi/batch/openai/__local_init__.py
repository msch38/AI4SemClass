import os
import sys
import argparse
from openai import OpenAI

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, "..", "..", ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *


def get_openai_results(file: str, split: bool = False) -> list:
    """
    Liest die Ergebnisse aus einer OpenAI-Datei und gibt sie als Liste zurück.
    :param file: Pfad zur OpenAI-Datei.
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


def create_openai_batch(batch_file: str, requests: list):
    """
    Erstellt einen Batch-Job für die OpenAI API.
    :param batch_file: Pfad zur Batch-Datei, die die Anfragen enthält.
    :param requests: Liste von Anfragen, die an die API gesendet werden sollen.
    :return: Batch-Job-Objekt.
    """
    
    # Speichert die Batch-Datei lokal
    store_local_batchfile(batch_file, requests)

    # Client für die OpenAI API
    client = OpenAI(api_key=api_key_openai)

    # lädt die Batch-Datei hoch
    uploaded_file = client.files.create(
        file=open(batch_file, "rb"),
        purpose = "batch",
    )

    # Erstellen und Absenden des Batch-Jobs
    batch_job = client.batches.create(
        input_file_id=uploaded_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    print(batch_job.id)

    # Umbenennen der Batch-Datei mit der Job-ID
    try:
        os.rename(batch_file, batch_file.replace("%s.jsonl" % datum, "%s.jsonl" % batch_job.id.replace("/", "_")))
    except:
        print("Manchmal lassen sich Batch-Prozesse erzeugen, aber nicht wirklich ablegen und starten - ohne Fehlermeldung!")
        print("Bitte unter folgender URL manuell prüfen, ob der Batch-Vorgang hochgeladen wurde: https://platform.openai.com/batches/")
        print("Erscheint dort nicht die ID %s, ging etwas schief. Die Abfrage über 'get_batch.py' bringt in diesen Fällen nichts!" % batch_job.id)
        print("Die Batch-Datei konnte zudem nicht umbenannt werden; sie liegt unter %s" % batch_file)
        pass

    return batch_job
