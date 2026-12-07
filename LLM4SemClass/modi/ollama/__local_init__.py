import os
import sys

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, "..", ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *


def get_ollama_results(file: str, key: str) -> list:
    """
    Liest die Ergebnisse aus einer Ollama-Datei und gibt sie als Liste zurück.
    :param file: Pfad zur Ollama-Datei.
    :param key: Schlüssel, der angibt, welche Informationen extrahiert werden sollen ('both', 'sentences', 'mappings').
    :return: Liste der Ergebnisse, die entweder Sätze, Zuordnungen oder beides enthalten.
    """

    results = []
    with open(file, mode="r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if line:
                line = json.loads(line)
                results.append(line[key] if key != "both" else "%s\n\nAntwort: %s" % (line['sentences'], line['mappings']))
    return results

# Regex zum Entfernen von Reasoning-Ausgaben
clean_regexp = re.compile(r'<think>.+?</think>', re.MULTILINE | re.DOTALL)


def clean_response(response: str) -> str:
    """
    Entfernt die Reasoning-Ausgabe, sofern enthalten.
    :param response: Die Antwort von Ollama.    
    :return: Bereinigte Antwort ohne unerwünschte Tags.
    """

    if "<think>" in response:
        response = clean_regexp.sub('', response)
    return response.strip()
