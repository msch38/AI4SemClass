import os
import json
import traceback
import regex as re
import unicodedata
from natsort import natsorted
from __vars__ import model_mapping_keys, model_mapping, sorting_keys

# Stammverzeichnis des Projekts
project_dir = os.path.dirname(os.path.realpath(__file__))

# Default-Pfade für die Eingabedateien
default_paths = {
    "sachgruppen": os.path.join(project_dir, "input_data", "sachgruppen", "sachgruppen_bearbeitet.txt"),
    "goldstandard": os.path.join(project_dir, "input_data", "goldstandard", "shuffle_pfwb1000_ohne_sg.txt"),
    "goldstandard_kontrolle": os.path.join(project_dir, "input_data", "goldstandard", "shuffle_pfwb1000_mit_sg.txt"),
    "instructions": os.path.join(project_dir, "input_data", "instructions", "instructions.txt"),
}

# Regex-Ausdrücke für die Verarbeitung von Text
regex_split_mapping = re.compile(r'\D+', re.MULTILINE)
regex_numbers = re.compile(r'\b\d{4}\b')


def get_sachgruppen(path: str = "") -> dict:
    """
    Liest die Sachgruppen aus einer Datei und gibt sie als Dictionary zurück.
    :param path: Optionaler Pfad zur Datei der Sachgruppen.
    :return: Dictionary mit Sachgruppen als Schlüssel und deren Bedeutungen als Integer-Wert.
    """

    if path == "":
        path = default_paths["sachgruppen"]
    sachgruppen = read_file(path)
    return sachgruppen.strip().split("\n")


def get_bedeutungen(path: str = "") -> list:
    """
    Liest die Bedeutungen aus einer Datei und gibt sie als Liste zurück.
    :param path: Optionaler Pfad zur Datei der Bedeutungen.
    :return: Liste der Bedeutungen.
    """

    return read_file(path if path != "" else default_paths["goldstandard"]).strip().split("\n")


def get_evaluation(path: str = "") -> dict:
    """
    Liest die Sachgruppen und deren Bedeutungen aus einer Datei und gibt sie als Dictionary zurück.
    :param path: Optionaler Pfad zur Datei des Goldstandards.    
    :return: Dictionary mit Sachgruppen als Schlüssel und deren Bedeutungen als Integer-Wert.
    """

    file = read_file(path if path != "" else default_paths["goldstandard_kontrolle"]).strip().split("\n")
    output = {}
    for line in file:
        line = line.strip()
        if line != "":
            cols = line.split("\t")
            if len(cols) == 2:
                # bedeutung = sachgruppe
#                 try:
                output[cols[0]] = int(cols[1])
#                 except:
#                     print(cols)
#                     output[cols[0]] = int(re.sub(r'^(\d+).*', '\g<1>', cols[1]))
#                     print(output[cols[0]])
#                     pass
    return output


def get_instructions(path: str = "") -> str:
    """
    Liest die Anweisungen aus einer Datei und ersetzt Platzhalter für Sachgruppen.
    :param path: Optionaler Pfad zur Anweisungsdatei.
    :return: Formatierte Anweisung als String.
    """

    sachgruppen = get_sachgruppen()
    system_message = read_file(path if path != "" else default_paths["instructions"])
    system_message = system_message.replace("___SACHGRUPPEN___", "\"\n%s\n\"" % "\n".join(["%s\t%s" % (k, v) for k, v in sachgruppen.items()]))
    return system_message.strip().replace('"', '\\"').replace("\n", '\\n').replace("\t", "\\t")


def read_file(file: str) -> str:
    """
    Liest den Inhalt einer Datei und gibt ihn als String zurück.
    :param file: Pfad zur Datei.
    :return: Inhalt der Datei als String.
    """

    try:
        with open(file, mode="r", encoding="utf-8") as f:
            content = f.read()
        return content
    except Exception as e:
        print(traceback.format_exc())
        exit(2)


def check_length(sentences: list, bedeutungen: list) -> None:
    """
    Prüft, ob die Anzahl der Sätze mit den Bedeutungen übereinstimmt und bricht andernfalls ab.
    :param sentences: Liste der Beispielsätze.
    :param bedeutungen: Liste der Bedeutungen.
    """

    len_sentences, len_bedeutungen = len(sentences), len(bedeutungen)
    if len_sentences != len_bedeutungen:
        print("Die Anzahl der Beispielsätze und Bedeutungen ist nicht identisch! (%s vs. %s)" % (len_sentences, len_bedeutungen))
        print("Bitte geben Sie via '--bedeutungen' dieselbe Datei an, die Sie für die Erstellung der Beispielsätze verwendet haben.")
        exit(2)


def save_batch_info(path: str, job: str, datum: str, args: dict) -> None:
    """
    Fügt Informationen über den letzten Batch-Aufruf in eine Logdatei ein.
    :param path: Pfad zur Logdatei
    :param job: Batch-ID
    :param datum: Datum.
    :param args: Optionen für den Batch-Aufruf, z.B. {"model": "anthropic", "temperature": 0.7}
    """

    with open(os.path.join(path, "last_batch_calls.txt"), mode="a", encoding="utf-8") as f:
        f.write("%s\t%s\n" % (datum, job))
        if args:
            f.write("\tOptionen:\n")
            for k, v in args.items():
                f.write("\t\t%s: %s\n" % (k, v if v else "default"))
        f.write("==========================================================\n")

    print("Die ID wurde in 'last_batch_call.txt' angefügt. Prüfen Sie über 'get_batch.py' mit Parameterübergabe dieser ID den Status/die Ergebnisse des Batch-Vorgangs.")
    print("Batch-ID: %s" % job)


def extract_unique_numbers(numbers: str | list) -> list:
    """
    Extrahiert eindeutige Zahlen aus dem gegebenen Text oder der Liste.
    :param numbers: Eingabetext oder Liste, die 4-stellige Zahlen enthält.
    :return: Sortierte Liste eindeutiger 4-stelliger Zahlen (int).
    """

    if type(numbers) is list:
        numbers = ", ".join(numbers)

    return sorted(set(map(int, regex_numbers.findall(numbers))))


def analyse(results: list, bedeutungen: list, goldstandard: dict, verbose:bool = False) -> None:
    """
    Analysiert die Ergebnisse und vergleicht sie mit dem Goldstandard.
    Kategorisiert die Ergebnisse in korrekt, knapp daneben und falsch.
    :param results: Liste der Ergebnisse, die analysiert werden sollen. 
    :param bedeutungen: Liste der Bedeutungen, die den Ergebnissen entsprechen.
    :param goldstandard: Dictionary mit den Goldstandard-Werten für die Bedeutungen.
    :param verbose: Ergebnis jeder Prüfung in der Shell ausgeben.
    """

    korrekt, knapp, falsch = {}, {}, {}
    i = 0
    for result in results:
        bedeutung = bedeutungen[i]
        extracted_numbers = extract_unique_numbers(result)
        gold = goldstandard[bedeutung]

        if any(number == gold for number in extracted_numbers):
            korrekt[bedeutung] = extracted_numbers
            if verbose is True:
                print("passt %s\t%s\t%s", (bedeutung, "; ".join([str(x) for x in extracted_numbers]), gold))
        elif any(str(number)[:2] == str(gold)[:2] for number in extracted_numbers):
            knapp[bedeutung] = extracted_numbers
            if verbose is True:
                print("knapp %s\t%s\t%s", (bedeutung, "; ".join([str(x) for x in extracted_numbers]), gold))
        else:
            falsch[bedeutung] = extracted_numbers
            if verbose is True:
                print("falsch %s\t%s\t%s", (bedeutung, "; ".join([str(x) for x in extracted_numbers]), gold))

        i += 1

    print(f"Korrekte Zuordnungen: {len(korrekt)}")
    print(f"Knapp daneben (erste 2 Ziffern): {len(knapp)}")
    print(f"Falsche Zuordnungen: {len(falsch)}")
    # print(f"Number of keys with errors (missing in gold standard): {len(error_keys)}")
    print(f"Total keys processed: {len(korrekt) + len(knapp) + len(falsch)}")
    print(f"Total keys in text_files_dict: {i}")


def store_local_batchfile(file: str, requests: list) -> None:
    """
    Speichert eine Liste von Batch-Anfragen als JSON-Zeilen in einer Datei.
    :param file: Pfad zur Ausgabedatei.
    """

    with open(file.replace("/", "_"), mode="w", encoding="utf-8") as f:
        for request in requests:
            f.write("%s\n" % json.dumps(request, ensure_ascii=False))


def store_results(file: str, content: str | bytes, model: str, mode: str = "w") -> None:
    """
    Speichert die Ergebnisse in einer Datei und sortiert sie nach einem bestimmten Schlüssel.
    :param file: Pfad zur Ausgabedatei.
    :param content: Inhalt, der in die Datei geschrieben werden soll (als String oder Bytes
    :param model: Modellname, um den Sortierschlüssel zu bestimmen.
    :param mode: Modus zum Öffnen der Datei ('w' für Text, 'wb' für Bytes).
    """

    file = file.replace("/", "_")
    if mode == "wb":
        with open(file, mode="wb") as f:
            f.write(content)
    else:
        with open(file, mode="w", encoding="utf-8") as f:
            f.write(content)

    # ggf. ist die Ausgabe nicht mehr in der richtigen Reihenfolge    
    with open(file, mode="r", encoding="utf-8") as f:
        unsorted_data = [json.loads(line) for line in f]
    sorted_data = natsorted(unsorted_data, key=lambda x: x.get(sorting_keys[model], ""))
    with open(file, mode="w", encoding="utf-8") as f:
        for item in sorted_data:
            f.write("%s\n" % json.dumps(item))


def remove_control_characters(s: str) -> str:
    """
    Entfernt Steuerzeichen aus einem String.
    :param s: Eingabestring.
    :return: String ohne Steuerzeichen.
    """

    return "".join(ch for ch in s if unicodedata.category(ch)[0] != "C").strip()


def get_model(model: str) -> str:
    """
    Falls die Kurzschreibweise eines Models übergeben wurde, wird dessen
    ausführlicher Name zurückgegeben. Beispiel: mistral -> mistral-medium-latest
    :param model:
    :return: Modelname
    """

    model = model.strip()
    return model_mapping[model] if model in model_mapping_keys else model
