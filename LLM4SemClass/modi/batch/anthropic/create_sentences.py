from __local_init__ import *

parser = argparse.ArgumentParser(description='Anthropic-Batch-API: Erzeugt Beispielsätze')
parser.add_argument('--model', default="claude-sonnet-4-20250514", type=str, help="Modellname")
parser.add_argument('--bedeutungen', default="", type=str, help="Datei zu den zu verarbeitenden Bedeutungen")
parser.add_argument("--temperature", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-p", default=1, type=float, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-k", default=50, type=int, help="Nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
args = vars(parser.parse_args())

model = get_model(args["model"])
bedeutungen = get_bedeutungen(args['bedeutungen'])

requests, i = [], 0
# Für jede Bedeutung wird eine Anfrage erstellt (als Request-Objekt der API)
for bedeutung in bedeutungen:
    i += 1
    requests.append(
        Request(
            custom_id="%s-%s" % (datum, i),
            params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=1000,
                temperature=args["temperature"],
                # top_p=args["top_p"],
                # top_k=args["top_k"],
                messages=[{
                    "role": "user",
                    "content": prompt_sentences % bedeutung,
                }],
            ),
        ))

# Ausführung der Batch-Anfrage
batch_job = create_anthropic_batch(
    batch_file=os.path.join(cwd, "batches", "1_sentences", "%s.jsonl" % datum),
    requests=requests,
)

# Speichern der Batch-Informationen
save_batch_info(os.path.join(cwd, "batches"), batch_job.id, datum, args)
