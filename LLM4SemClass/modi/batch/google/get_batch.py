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

client = genai.Client(api_key=api_key_google)

# Prüft den Status des Batch-Vorgangs und wartet, bis er abgeschlossen ist
while True:
    batch_job = client.batches.get(name=job_name)
    if batch_job.state.name in ('JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED'):
        break
    print("Batch-Vorgang noch nicht abgeschlossen. Aktueller Status: %s. Frage Status in 30s erneut ab..." % batch_job.state.name)
    sleep(30)

print("Batch-Vorgang abgeschlossen mit Status: %s" % batch_job.state.name)
if batch_job.state.name == 'JOB_STATE_FAILED':
    print("Error: %s" % batch_job.error)

if batch_job.state.name == 'JOB_STATE_SUCCEEDED':
    result_file_name = batch_job.dest.file_name
    print("Lade Datei herunter...")
    file_content_bytes = client.files.download(file=result_file_name)
    file_content = file_content_bytes.decode('utf-8')

    output_file = "%s.jsonl" % job_name.replace("/", "_")
    content = ""
    with open(os.path.join(cwd, 'results', part, output_file), mode="w", encoding="utf-8") as f:
        for line in file_content.splitlines():
            line = line.strip()
            if line:
                content += "%s\n" % line
    if content:
        # Speichert die Ergebnisse in der Datei
        store_results(os.path.join(cwd, 'results', part, output_file), content, "google")
        print("Datei gespeichert unter %s" % os.sep.join(['results', part, output_file]))
else:
    print("Batch-Vorgang fehlgeschlagen: %s" % batch_job.state.name)