# Sachgruppen-Inferenz mit Hilfe von BERT-Modellen

Auf BERT basierende Encoder-Modelle werden eingesetzt, um Bedeutungsangaben in einem Dialektwörterbuch in vorgegebene Kategorien einzuordnen.

Dazu wird ein vortrainiertes Basismodell des Typs BERT bzw. dessen Varianten mit Daten aus Dialektwörterbuchen nachtrainiert (im Folgenden auch als *Finetuning* bezeichnet). Das nachtrainierte Modell wird für die Inferenz von Sachgruppen genutzt. Im Folgenden wird dieses Modell als *Inferenzmodell* bezeichnet.

Die Inferenz basiert auf Prototypen. Für jede trainierte Sachgruppe wird mit Hilfe des Inferenzmodells für jedes Beispiel aus den Trainingsdaten jeweils ein Embedding berechnet. Der Mittelwert dieser Embeddings ergibt den Prototypen für die Sachgruppe. Er wird als repräsentativ für die Sachgruppe angenommen. Über eine Isotonische Regression wird aus den Embeddings der Validierungsdaten die Kalibrierung des Top-Scores im Hinblick auf die Accuracy ermittelt. 

Das Inferenzmodell berechnet das Embedding für ein unbekanntes Beispiel und vergleicht es mit allen Prototypen. Die Ergebnisse werden Ähnlichkeit sortiert und somit die ähnlichsten Prototypen (und damit auch die am besten passenden Sachgruppen) ermittelt.  Als Ähnlichkeitsmaß zwischen Embeddings und Prototypen wird die Kosinus-Ähnlichkeit (cosine similarity) verwendet. Über die Kalibrierungskurve des Top-Scores kann eine Abschätzung der Wahrscheinlichkeit dafür angeben werden, dass die richtige Sachgruppe innerhalb der Top-3 liegt.

Vorteile der Methode: 

- Es stehen zahlreiche offene vortrainierte Basismodelle in Hugging Face zur Verfügung. 
- Mit der Sentence Transformer Bibliothek kann eine ausgereifte Bibliothek mit einer High-Level-API unter Python eingesetzt werden. 
- Das Finetuning der Basismodelle kann mit einer günstigen Mittelklasse-GPU durchgeführt werden. Daher ist jederzeit ein weiteres bzw. erneutes Finetuning möglich.
- Die Inferenzmodelle können lokal installiert und betrieben werden.
- Die Inferenz erfordert nur geringe Rechenleistung: Die Prototypen werden für ein Inferenzmodell einmalig berechnet und persistent gespeichert. Die Inferenz selbst besteht aus der Berechnung des Embeddings für das unbekannte Beispiel und der Berechnung der Konsinus-Ähnlichkeit mit den Prototypen. Diese Berechnungen können auf einer CPU ausgeführt werden.

## Installation

Installation der notwendigen Zusatzbibliotheken (vgl. setup.sh/setup.p1s):

```bash
pip install -r requirements.txt
```

Es wird Python >= 3.12 vorausgesetzt.

Verifiziert wurde die Lauffähigkeit in folgender Umgebung:

- WSL mit Ubuntu 24.04.4 LTS unter Windows 11 Pro 25H (Build: 26200.8655). 

- Nvidia-Treiber in Windows: 596.72. 
- Graphikarte für CUDA-Unterstützung: Nvidia Quadro RTX 5000
- Python 3.12.3

PyTorch setzt für die CUDA-Unterstützung je nach Version eine bestimmte Mindestversion der Nvidia-Treiber voraus. Ggf. muss eine aktuelle Version nachinstalliert werden.

## Training

Es können alle Modelle nachtrainiert werden, die zusammen mit der [Sentence Transformers Bibliothek](https://sbert.net/index.html) einsetzbar sind. Die Konfiguration erfolgt über die Kommandozeile. Die Argumente mit ihren Default-Werten sind in `_argparse_train.py` definiert. Häufig verwendete Argumente sind:

- `--model-tag` vergibt für das nachtrainierte Modell die Kurzbezeichnung `model_tag`.
- `--base_model` gibt an, welches Basismodel trainiert wird (Hugging Face Model Name). 
- `--train-dictionary` definiert die Datenbasis und damit implizit auch die Pfade für das Lesen der Trainingsdaten. Vgl. dazu die Default-Definitionen in `_argparse_train.py`.
- `--download-path` gibt an, wo das Basismodell abgelegt wird bzw. abgelegt ist. Das Basismodell wird automatisch von Hugging Face geladen, falls es noch nicht vorhanden ist.

Beispiel für einen Aufruf (Verwendung der Datenbasis `pfwb`, d. h. des Pfälzischen Wörterbuchs):

```
python train_pipeline.py --base-model aari1995/German_Semantic_STS_V2 \ 
--model-tag aari-v2 --download-path "/home/user/.cache/huggingface/hub" \
--train-dictionary "pfwb"
```

Als Input für Training und Test werden Textdateien erwartet, in denen pro Zeile jeweils Text und die Nummer der Sachgruppe durch einen Tabulator getrennt vorliegen. Die Zuordnung zwischen Sachgruppennummer und der textuellen Beschreibung der Sachgruppe ist in einer separaten Datei abgelegt.

Ausschließlich mit deutschen Daten vortrainierte Modelle haben sich in den Tests als besser geeignet erwiesen als multisprachliche Modelle. Beispiele für deutsch vortrainierte Modell aus Hugging Face:

- aari1995/German_Semantic_STS_V2
- LSX-UniWue/ModernGBERT_134M
- LSX-UniWue/ModernGBERT_1B
- GottBERT/GottBERT_filtered_base_last

Die größeren BERT-Modelle (Architektur BERT Large und Nachfolger mit Embedding Size 1024 und größer) lieferten in unseren Evaluierungen bessere Ergebnisse als die Modelle mit BERT-Base-Architektur (Embedding Size 768). Zudem hat sich für unsere Corpora das Training mit einer zusätzlichen Dense Layer der Dimension 256 (Default) als vorteilhaft erwiesen. Größere Embeddings lieferten keine höhere Accuracy.

## Inferenz

Es können alle Modelle für die Inferenz genutzt werden, die zusammen mit der [Sentence Transformers Bibliothek](https://sbert.net/index.html) einsetzbar sind. Die Konfiguration erfolgt über die Kommandozeile. Die Argumente mit ihren Default-Werten sind in `_argparse_inference.py` definiert. Häufig verwendete Argumente sind:

- Der Pfad zum Models **muss** als erstes Argument angegeben werden (vgl. [Training](#Trainin)).
- `--test-dictionary` definiert die Datenbasis und damit implizit auch die Pfade für das Lesen der Testdaten für die Prototypenbildung und die Pfade für das Sichern bzw. Lesen der berechneten Prototypen und das Schreiben der Resultate der Inferenz.  Vgl. dazu die Default-Definitionen in `_argparse_inference.py`. **Vorsicht**: Unterverzeichnisse werden **nicht** automatisch angelegt.
- `enforce_proto_rebuild`: Wenn gesetzt, werden die Prototypen und die Kalibrierungsdaten für die Berechnung der Wahrscheinlichkeiten (s. u.) auch dann neu berechnet, wenn sie entsprechend bereits existieren (andernfalls werden sie geladen und nicht neu berechnet).

Beispiel für einen Aufruf:

```
python inference_pipeline.py data/output/models/aari-v2_pfwb_mnr_3e_64b_256d \
--test-dictionary "pfwb"
```

Die Inferenz mit vorberechneten Prototypen kann auf der CPU ausgeführt werden: Im Test ca. 8 Klassifikationen pro Sekunde (mit Persistenz in Textdatei). Getestete Konfiguration: Lenovo P14 mit AMD Ryzen 7 Pro 7840U, Python 3.13.14, Sentence-Transformers 5.6.0, Model: aari1995/German_Semantic_STS_V2 mit Projektion auf 256 Komponenten.

### Ausgabeformat

Die Ergebnisse der Inferenz werden in einer CSV-Datei (Spaltentrenner: Tab) zeilenweise pro überprüftem Beleg gespeichert. Format einer Zeile (vgl. `inference_pipeline.py`):

| Spalten | Inhalt                                                       |
| ------- | ------------------------------------------------------------ |
| 1       | Bedeutung (Sample)                                           |
| 2       | Sachgruppennummer (Sample)                                   |
| 3       | Beschreibung Sachgruppe (Sample)                             |
| 4       | Sachgruppennummer (Inferenz)                                 |
| 5       | Aus dem Score errechnete Treffergenauigkeit (Accuracy) (0 <= p <= 1) |
| 6       | Top-Score Score der Inferenz                                 |
| 7       | Zweitbester Score                                            |
| 8       | Drittbester Score                                            |
| 9       | Beschreibung der Sachgruppe (Inferenz)                       |
| 10      | Inferenz entspricht der Referenz (**T**rue / **F**alse)      |
| 11      | Referenz-Sachgruppe in den Top 3 der Inferenz (**T**rue / **F**alse) |
| 12      | Referenz-Sachgruppe in den Top 5                             |
| 13      | Referenz-Sachgruppe in den Top 10                            |
| 14      | Referenz-Sachgruppe in den Top 20                            |
| 15      | Referenz-Sachgruppe in den Top 50                            |
| 16 - 25 | Top 10 der Sachgruppen (Inferenz, absteigender Score)        |
| 26 - 35 | Beschreibung der Top 10                                      |

## Daten

Im Repository ist unter ./data/input/pfwb der Train-/Test-/Validation-Split (80/10/10) für den Korpus des Pfälzischen Wörterbuchs abgelegt, ebenso wie der komplette aufbereitete Datensatz. Bei Bedarf kann daraus ein angepasster Split erzeugt werden.

Die Beschreibung der Sachgruppen ist unter ./data/input/taxonomie/post abgelegt.