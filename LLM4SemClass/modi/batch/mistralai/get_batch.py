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


client = Mistral(api_key=api_key_mistralai)

# Prüft den Status des Batch-Vorgangs und wartet, bis er abgeschlossen ist
batch_job = client.batch.jobs.get(job_id=args['batch'])
while batch_job.status in ["QUEUED", "RUNNING"]:
    batch_job = client.batch.jobs.get(job_id=batch_job.id)
    print("Batch-Vorgang noch nicht abgeschlossen\nWarte 30s...")
    sleep(30)

print("Batch-Vorgang abgeschlossen mit Status: %s" % batch_job.status)

if batch_job.status == "SUCCESS" and batch_job.output_file is not None:
    print("Lade Datei herunter...")
    output_file_stream  = client.files.download(file_id=batch_job.output_file)
    output_file = "%s.jsonl" % batch_job.id
    # Speichert die Ergebnisse in der Datei
    store_results(os.path.join(cwd, 'results', part, output_file), output_file_stream.read(), "mistralai", "wb")
    print("Datei gespeichert unter %s" % os.sep.join(['results', part, output_file]))
else:
    print("Batch-Vorgang fehlgeschlagen: %s" % batch_job.state.name)