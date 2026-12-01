import os
import sys
import argparse
from google import genai
from google.genai import types

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, "..", "..", ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *


def get_google_results(file: str, split: bool = False) -> list:
    """
    Liest die Ergebnisse aus einer Google Batch-Datei und gibt sie als Liste zurück.
    :param file: Pfad zur Batch-Datei
    :param split: Ob die Ergebnisse in Sachgruppen aufgeteilt werden sollen
    :return: Liste der Ergebnisse
    """

    results = []
    with open(file, mode="r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if line != "":
                _ = json.loads(line)['response']['candidates'][0]['content']['parts'][0]['text']
                if not split:
                    results.append(_)
                else:
                    results.append(regex_split_mapping.split(_))
    return results


def create_google_batch(batch_file: str, requests: list, model:str):
    """
    Erstellt eine Google Batch-Datei und lädt sie hoch.
    :param batch_file: Pfad zur Batch-Datei
    :param requests: Liste der Anfragen für die Batch-Datei
    :param model: Modellname für die Batch-Anfragen
    :return: Batch-Job-Objekt
    """

    # Speichert die Batch-Datei lokal
    store_local_batchfile(batch_file, requests)

    # Client für die Google GenAI API
    client = genai.Client(api_key=api_key_google)
    
    # lädt die Batch-Datei hoch
    uploaded_file = client.files.upload(
        file=batch_file,
        config=types.UploadFileConfig(display_name='my-batch-requests-%s' % datum, mime_type='jsonl')
    )

    # Erstellen und Absenden des Batch-Jobs
    batch_job = client.batches.create(
        model=model,
        src=uploaded_file.name,
        config={
            'display_name': "file-upload-job-%s" % datum
        },
    )

    # Umbenennung der Batch-Datei, um den Job zu kennzeichnen
    os.rename(batch_file, batch_file.replace("%s.jsonl" % datum, "%s.jsonl" % batch_job.name.replace("/", "_")))

    return batch_job
