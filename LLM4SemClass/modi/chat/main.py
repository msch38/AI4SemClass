import traceback
from __local_init__ import *
from __argparse__ import args

model = get_model(args["model"])

bedeutung = args["bedeutung"].strip()
if bedeutung.strip() == "":
    print("Bitte eine Bedeutung eingeben!")
    exit(2)

# Erstellt das LangChain-Objekt für das gegebene Modell
llm = get_langchain_wrapper(
    options={
        "model": model,
        "temperature": args["temperature"],
        # "top_p": args["top_p"],
        # "top_k": args["top_k"],
        "max_tokens": 1000,
        "max_retries": 2,
    }
)
if llm is None:
    print("Bitte wählen Sie ein unterstütztes Modell aus.")
    exit(2)

sachgruppen = get_sachgruppen(args["sachgruppen"])

try:
    # Generierung der Beispielsätze für die Bedeutung
    response = llm.invoke([("user", prompt_sentences % bedeutung)])
    sentences = get_response(response)

    # Generierung der Zuordnungen für die Bedeutung
    response = llm.invoke([("user", prompt_mapping % (bedeutung, sentences, sachgruppen))])
    mappings = get_response(response)

    # Ausgabe der Ergebnisse
    print("Ergebnisse für Bedeutung '%s':\n" % bedeutung)
    print(sentences)
    print("\n\n=================================================================\n\n")
    print("Antwort: %s" % mappings)
except Exception as e:
    print(traceback.format_exc())
    exit(2)
