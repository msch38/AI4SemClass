from __local_init__ import *

parser = argparse.ArgumentParser(description="Google-Batch-API: Ordnet jedem Beispielsatz die Sachgruppen zu")
parser.add_argument('sentences', type=str, help="Datei zu den erzeugten Beispielsätzen")
parser.add_argument('--model', default="gemini-2.5-flash", type=str)
parser.add_argument('--bedeutungen', default="", type=str, help="Datei zu den zu verarbeitenden Bedeutungen")
parser.add_argument('--sachgruppen', default="", type=str, help="Datei zu den Sachgruppen")
parser.add_argument("--temperature", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-p", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-k", default=50, type=int, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
args = vars(parser.parse_args())

model = get_model(args["model"])
sentences = get_google_results(args["sentences"])
sachgruppen = get_sachgruppen(args["sachgruppen"])
bedeutungen = get_bedeutungen(args["bedeutungen"].strip())
check_length(sentences, bedeutungen)

requests, i = [], -1
# Für jeden Beispielsatz wird eine Anfrage zur Zuordnung erstellt (als Liste aus Dictionaries)
for sentence in sentences:
    i += 1
    requests.append({
        "key": "%s-%s" % (datum, i+1),
        "request": {
            "contents": [{
                "parts": [{
                    "text": prompt_mapping % (bedeutungen[i], sentence, sachgruppen)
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
    batch_file=os.path.join(cwd, "batches", "2_mappings", "%s.jsonl" % datum),
    requests=requests,
    model=model,
)

# Speichern der Batch-Informationen
save_batch_info(os.path.join(cwd, "batches"), batch_job, datum, args)
