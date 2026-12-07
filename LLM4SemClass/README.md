# Note: 
This part of the repository is an updated version of the original, which can be found at [https://gitlab.lrz.de/badw-data/AI4SemClass/-/tree/v1](https://gitlab.lrz.de/badw-data/AI4SemClass/-/tree/v1). It contains both the original experiments in full and the web application. For classification in Stage 3, we used _experiments/modi/batch/openai_. 

# LLM4SemClass: Semantische Klassifikation lexikographischer Inhalte mithilfe künstlicher Intelligenz?

**Ergebnisse einer Studie zur Erweiterung des Bayerischen Wörterbuchs um Ontologie mithilfe von LLMs.**

## Lizenz / Zitiervorschlag

Siehe Dateien `README.md` und `LICENSE` im Stammverzeichnis des Projekts
sowie die Dateien `LICENSE` und `NOTICE` in den Verzeichnissen `experimente/input_data/goldstandard`
und `experimente/input_data/sachgruppen` bzw. `webapp/app/core/data`.

## Aktualität

- Die APIs und Python-Bibliotheken sind mit Stand Juli 2025 aktuell und funktionsfähig.<br>
  Die Datei `__install__/requirements.txt` enthält die Versionsangaben, um eine bessere Reproduzierbarkeit zu ermöglichen.
- Der Code enthält den bisher besten Workflow bzw. die besten Prompts.<br>
  Frühere Prompts sind im Ordner `input_data/previous`.
- Die Bash-Scripte sind auf Linux ausgerichtet, funktionieren aber über entsprechende Umgebungen auch unter Windows/Mac. Hier wären allerdings ggf. Anpassungen nötig (z. B.
  _python_ statt _python3_)

## Hinweis: offene Modelle

Über die Installation von [ollama](https://ollama.com/download) können Open-Source-Modelle lokal (bzw. auf einem geeigneten Server)
verwendet werden.<br>
Bedenken Sie jedoch bitte, dass hierfür eine leistungsstarke Grafikkarte benötigt wird!
Selbst auf dutzenden CPUs benötigt eine Abfrage deutlich länger, als auf einer gängigen GPU.
<br>
Für unsere Experimente verwendeten wir eine V100 mit 16GB VRAM unter Ubuntu.
Je nach Modell benötigte sie zwischen zwei und zehn Stunden für die Bearbeitung des Goldstandards.

Ein Aufruf könnte z. B. wie folgt aussehen:

```bash
python3 modi/ollama/main.py input_data/goldstandard/shuffle_pfwb1000_ohne_sg.txt --is-file --model qwen2.5 
```

## Hinweis: proprietäre Dienste

Von Zeit zu Zeit kann es vorkommen, dass die proprietären Modelle/Dienste nicht verfügbar sind und
die Batch-Vorgänge scheitern. In unseren Tests bemerkten wir dies bei Mistral und dem Modell _mistral-medium-latest_.
Hier hilft nur eins: Warten.

# Ergebnisse

Die Ergebnisse wurden auf der FORGE 2025 in Rostock präsentiert.<br>
Unseren Beitrag finden Sie unter [https://doi.org/10.5281/zenodo.17178256](https://doi.org/10.5281/zenodo.17178256).<br><br>
Im Repositorium sind im Ordner `modi/batch/openai/results` lediglich die Ausgaben der Batch-Verarbeitung
von Chat-GPT 4.1 enthalten, da die Speicherung aller Tests das Repositorium um einige hundert Megabytes
aufgebläht hätte.

# Danksagung

Herzlicher Dank gilt der _Gesellschaft der Freunde_ der Bayerischen Akademie der Wissenschaften,
die unsere Experimente durch die Bereitstellung der nötigen Sachmittel förderte.
<br>
Dem Leibniz-Rechenzentrum (LRZ) gilt ebenfalls großer Dank für die Bereitstellung der KI-Infrastruktur.

# Beispiele

## Codeausführung

```bash
#
# Lokale Modelle via Ollama
#

# Alle Bedeutungen des Goldstandards mit Qwen2.5 zuordnen
python3 modi/ollama/main.py input_data/goldstandard/shuffle_pfwb1000_ohne_sg.txt --is-file --model qwen2.5

# Die beiden Bedeutungen "Fußkette" und "Teufel" mit Mistral zuordnen
python3 modi/ollama/main.py "Fußkette; Teufel" --model Mistral

#
# Chat mittels LangChain 
#

# Chat über die API von MistralAI zur Zuordnung der Bedeutung "Fußkette"
# In __keysprod__.py müssen die entsprechend API-Keys eingetragen sein!
python3 modi/chat/main.py "Fußkette" --model mistral-medium-lastest

#
# Batch-Verarbeitung mehrere Bedeutungszuordnungen am Beispiel von OpenAI
# Die jeweils unterschiedliche $BATCH_ID muss der Ausgabe des vorangehenden Scripts entnommen werden!
#
python3 modi/batch/openai/create_sentences.py --model gpt-4.1
python3 modi/batch/openai/get_batch.py $BATCH_ID sentences
python3 modi/batch/openai/create_mappings.py modi/batch/openai/results/1_senctens/$BATCH_ID.jsonl --model gpt-4.1
python3 modi/batch/openai/get_batch.py $BATCH_ID mappings
python3 modi/analyse.py modi/batch/openai/results/2_mappings/$BATCH_ID.jsonl
```

## Parameter

Der Parameter `temperature` kann für jedes Modell angegeben werden. Bei den Werten `top_p` und `top_k` hängt es ganz vom Modell ab,
insbesondere bez. letzterem. Bitte daher zuerst die Dokumentation konsultieren oder mit einer einzelnen Bedeutung testen, ob die Anfrage funktioniert.
<br>
Die OpenAI-Batchverarbeitung aktzeptiert z. B. für ChatGPT-4.1 den Parameter `top_k` *nicht* und die Verarbeitung scheitertg dementgsprechend!

## Ausgaben der KI

Im Ordner `modi/batch/openai/` finden sich in `batch` und `results` die erzeugten
Batch-Dateien und die Ergebnisse der KI-Anfragen.  