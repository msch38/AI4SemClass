from __local_init__ import *

parser = argparse.ArgumentParser(description="Google-Batch-API: Erzeugt Beispielsätze")
parser.add_argument('--model', default="gemini-2.5-flash", type=str, help="Modellname")
parser.add_argument('--bedeutungen', default="", type=str, help="Datei zu den zu verarbeitenden Bedeutungen")
parser.add_argument("--temperature", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-p", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-k", default=50, type=int, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")

args = vars(parser.parse_args())

model = get_model(args["model"])

requests, i = [], 0
bedeutungen = get_bedeutungen(args["bedeutungen"])

#  Für jede Bedeutung wird eine Anfrage für Beispielsätze erstellt (als Liste aus Dictionaries)
for bedeutung in bedeutungen:
    i += 1
    requests.append({
        "key": "%s-%s" % (datum, i),
        "request": {
            "contents": [{
                "parts": [{
                    "text": prompt_sentences % bedeutung
                }]
            }],
            "generationConfig": {
                "temperature": args["temperature"],
                # "top_p": args["top_p"],
                # "top_k": args["top_k"],
            }
        },
    })

# Ausführung der Batch-Anfrage
batch_job = create_google_batch(
    batch_file=os.path.join(cwd, "batches", "1_sentences", "%s.jsonl" % datum),
    requests=requests,
    model=model,
)

# Speichern der Batch-Informationen
save_batch_info(os.path.join(cwd, "batches"), batch_job, datum, args)
