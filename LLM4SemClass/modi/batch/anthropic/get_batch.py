from __local_init__ import *
from time import sleep

parser = argparse.ArgumentParser(description="Prüft den Status des Batch-Vorgangs und lädt die Ergebnisse herunter")
parser.add_argument('batch', default="", type=str, help="Batch-ID")
parser.add_argument('part', default="", type=str, help="Verarbeitungsschritt", choices=['sentences', 'mappings'])
args = vars(parser.parse_args())

# Job-Name bzw. Batch-ID
job_name = args["batch"]
if job_name == "":
    print("Bitte geben Sie die ID des Batch-Vorgangs an, dessen Status geprüft werden soll.")
    exit(2)
if args["part"] == "" or args["part"] not in ['sentences', 'mappings']:
    print("Bitte geben Sie als zweites Argument an, ob der Batch-Vorgang die Beispielsätze ('sentences') enthält oder die Zuordnung ('mappings').")
    exit(2)
else:
    if args["part"] == "sentences":
        part = "1_sentences"
    elif args["part"] == "mappings":
        part = "2_mappings"

client = Anthropic(api_key=api_key_anthropic)

# Prüft den Status des Batch-Vorgangs und wartet, bis er abgeschlossen ist
while True:
    batch_job = client.messages.batches.retrieve(job_name)
    if batch_job.processing_status:
        if batch_job.processing_status in ['succeeded', 'expired', 'failed', 'cancelled', 'canceled', 'ended']:
            print("Lade Datei herunter...")
            output_file = "%s.jsonl" % job_name
            content = ""
            for entry in client.messages.batches.results(job_name):
                content += "%s\n" % entry.model_dump_json()
                
            # Speichert die Ergebnisse in der Datei
            store_results(os.path.join(cwd, 'results', part, output_file), content, "anthropic")
            print("Datei gespeichert unter %s" % os.sep.join(['results', part, output_file]))
            break
    print("Batch-Vorgang noch nicht abgeschlossen. Warte 30s...")
    sleep(30)
