from __local_init__ import *
from __argparse__ import args
import ollama

# Aktuelles Verzeichnis
cwd = os.path.dirname(os.path.realpath(__file__))
# Stammverzeichnis des Projekts
project_dir = os.path.realpath(os.path.join(cwd, ".."))
# Füge das Stammverzeichnis zum Python-Pfad hinzu, damit Module importiert werden können
sys.path.append(project_dir)
from __init__ import *

# Zurücksetzen der GPU
os.system("bash %s" % os.path.join(cwd, "gpu_reset.sh"))

# Optionen für die Generierung
options = {
    "temperature": args["temperature"],
    # "top_p": args["top_p"],
    # "top_k": args["top_k"],
    "num_ctx": args["context_length"],
}

model = get_model(args["model"])

# Dateiname für die Ergebnisse
file_name = model.replace(":", "_").replace("/", "_")

# Ausgabe-Verzeichnis festlegen
if args["output_dir"].strip() == "":
    output_dir = os.path.join(cwd, "results")
else:
    output_dir = os.path.join(cwd, "results", args["output_dir"].strip(), file_name)
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

sachgruppen = get_sachgruppen(args["sachgruppen"])
if args["is_file"] is True:
    bedeutungen = get_bedeutungen(args["bedeutungen"])
else:
    bedeutungen = args["bedeutungen"].split(";")

print("lade Model %s..." % model)

# Erstellung der Beispielsätze und anschließende Zuordnung je Bedeutung
results, i = [], 0
for bedeutung in bedeutungen:
    i += 1
    bedeutung = bedeutung.strip()
    print("%s\tgeneriere 10 Sätze für: %s\n\n" % (i, bedeutung))

    # Generierung der Beispielsätze
    response = ollama.generate(
        model=model,
        prompt=prompt_sentences % bedeutung,
        options=options
    )
    sentences = clean_response(response.response)
    if args["quiet"] is False:
        print(sentences)

    # Generierung der Zuordnungen für die Bedeutung
    response = ollama.generate(
        model=model,
        prompt=prompt_mapping % (bedeutung, sentences, sachgruppen),
        options=options
    )
    mappings = clean_response(response.response)

    if args["quiet"] is False:
        print("Antwort: %s" % mappings)
        print("\n\n===============================\n\n")

    # Speichern der Ergebnisse
    results.append({
        "bedeutung": bedeutung,
        "sentences": sentences,
        "mappings": mappings
    })

# Sicherstellen, dass das Ausgabe-Verzeichnis existiert
if not os.path.isdir(output_dir):
    os.makedirs(output_dir, exist_ok=True)

# Ausgabe der Ergebnisse in eine JSONL-Datei
with open(os.path.join(output_dir, "%s.jsonl" % file_name), mode="w", encoding="utf-8") as f:
    for result in results:
        json.dump(result, f, ensure_ascii=False)
        f.write("\n")
