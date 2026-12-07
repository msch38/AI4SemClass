from __local_init__ import *

parser = argparse.ArgumentParser(description='Mistral-Batch-API: Ordnet jedem Beispielsatz die Sachgruppen zu')
parser.add_argument('sentences', default="", type=str, help="Datei zu den erzeugten Beispielsätzen")
parser.add_argument('--model', default="mistral-medium-latest", type=str, help="Modellname")
parser.add_argument('--bedeutungen', default="", type=str, help="Datei zu den zu verarbeitenden Bedeutungen")
parser.add_argument('--sachgruppen', default="", type=str, help="Datei zu den Sachgruppen")
parser.add_argument("--temperature", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-p", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-k", default=50, type=int, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--endpoint", default="/v1/chat/completions", type=str)
args = vars(parser.parse_args())

model = get_model(args["model"])
sentences = get_mistral_results(args["sentences"])
sachgruppen = get_sachgruppen(args['sachgruppen'])
bedeutungen = get_bedeutungen(args['bedeutungen'])
check_length(sentences, bedeutungen)

requests, i = [], -1
# Für jeden Beispielsatz wird eine Anfrage zur Zuordnung erstellt (als Liste aus Dictionaries)
for sentence in sentences:
    i += 1
    requests.append({
        "custom_id": "request-%s-%s" % (datum, i + 1),
        "body": {
            "messages": [{
                "role": "user",
                "content": prompt_mapping % (bedeutungen[i], sentence, sachgruppen)
            }],
            "max_tokens": 1000,
            "temperature": args["temperature"],
            # "top_p": args["top_p"],
            # "top_k": args["top_k"],
        }
    })

# Ausführung der Batch-Anfrage
batch_job = create_mistral_batch(
    batch_file=os.path.join(os.path.join(cwd, "batches"), "2_mappings", "%s.jsonl" % datum),
    requests=requests,
    file_name='requests-%s' % datum,
    model=model,
    endpoint=args["endpoint"]
)

# Speichern der Batch-Informationen
save_batch_info(os.path.join(cwd, "batches"), batch_job.id, datum, args)
