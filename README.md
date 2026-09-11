# SagBERT: Sachgruppen-Inferenz mit Hilfe von BERT

SagBERT setzt Encoder-Modelle ein um Bedeutungsangaben in einem Dialektwörterbuch in vorgegebene Kategorien einzuordnen.

Dazu wird ein vortrainiertes Basismodell des Typs BERT bzw. dessen Varianten mit Daten aus Dialektwörterbuchen nachtrainiert (im Folgenden auch als *Finetuning* bezeichnet). Das nachtrainierte Modell wird für die Inferenz von Sachgruppen genutzt. Im Folgenden wird dieses Modell als *Inferenzmodell* bezeichnet.

Die Inferenz basiert auf Prototypen. Für jede trainierte Sachgruppe wird mit Hilfe des Inferenzmodells für jedes Beispiel aus den Trainingsdaten jeweils ein Embedding berechnet. Der Mittelwert dieser Embeddings ergibt den Prototypen für die Sachgruppe. Er wird als repräsentativ für die Sachgruppe angenommen.

Das Inferenzmodell berechnet das Embedding für ein unbekanntes Beispiel und vergleicht es mit allen Prototypen. Die Ergebnisse werden Ähnlichkeit sortiert und somit die ähnlichsten Prototypen (und damit auch die am besten passenden Sachgruppen) ermittelt.  Als Ähnlichkeitsmaß zwischen Embeddings und Prototypen wird die Kosinus-Ähnlichkeit (cosine similarity) verwendet.

Vorteile der Methode: 

- Es stehen zahlreiche offene vortrainierte Basismodelle in Hugging Face zur Verfügung. 
- Mit der Sentence Transformer Bibliothek kann eine ausgereifte Bibliothek mit einer High-Level-API unter Python eingesetzt werden. 
- Das Finetuning der Basismodelle kann mit einer günstigen Mittelklasse-GPU durchgeführt werden. Daher ist jederzeit ein weiteres bzw. erneutes Finetuning möglich.
- Die Inferenzmodelle können lokal installiert und betrieben werden.
- Die Inferenz erfordert nur geringe Rechenleistung: Die Prototypen werden für ein Inferenzmodell einmalig berechnet und persistent gespeichert. Die Inferenz selbst besteht aus der Berechnung des Embeddings für das unbekannte Beispiel und der Berechnung der Konsinus-Ähnlichkeit mit den Prototypen. Diese Berechnungen können auf einer CPU ausgeführt werden.

## Installation

Installation der notwendigen Zusatzbibliotheken (am besten in virtueller Umgebung, siehe setup.sh/setup.p1s):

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

Es können alle Modelle nachtrainiert werden, die zusammen mit der [Sentence Transformers Bibliothek](https://sbert.net/index.html) einsetzbar sind. Die Konfiguration erfolgt in `train_config.ini`:

- In der Sektion `[Model]` wird für das nachtrainierte Model eine Kurzbezeichnung `model_tag` vergeben. Der `base_model` gibt an, wo <code>Sentence Transformers</code> das Basismodel findet (Hugging Face Model Name oder Pfad im lokalen Dateisystem). 
- Die Sektion `[Train]` definiert die Trainingsparameter. `loss` muss `MultipleNegativesRankingLoss` oder eine der damit kompatiblen Verlustfunktionen für positive Paare sein (vgl. [Loss Overview](https://sbert.net/docs/sentence_transformer/loss_overview.html)). Das `loss_label` dient der Kennzeichnung der verwendeten Verlustfunktion im Namen des trainierten Modells (s. u.).
- In der Sektion `[Data]` wird definiert, welche Daten geladen werden und in welchen Verzeichnissen sie liegen. Der Name des Unterverzeichnisses, in dem das trainierte Modell gespeichert wird, ist in `trained_model` definiert, bspw. `aari_dibswbf_mnr_3e_64b_256d`: 
  - Kurzbezeichnung `aari`, Training auf Daten des "Dialektologischen Informationssystems von Bayerisch-Schwaben" (DIBS) sowie des "Fränkischen Wörterbuchs" (WBF) mit `MultipleNegativesRankingLoss` (`mnr`) in 3 Epochen (`3e`) mit Batchgröße 64 (`64b`) und einer Projektion der Embeddings auf die Dimension 256 (`256d`). 
  - Das trainierte Modell wird in `trained_model_path` gespeichert (wird automatisch angelegt). 
  

Als Input für Training und Test werden Textdateien erwartet, in denen pro Zeile jeweils Text und die Nummer der Sachgruppe durch einen Tabulator getrennt vorliegen. 
Die Zuordnung von Sachgruppennummer zu Beschreibung der Sachgruppe ist in einer separaten Daten abgelegt.

Ausschließlich mit deutschen Daten vortrainierte Modelle haben sich in den Tests als besser geeignet erwiesen als multisprachliche Modelle. Beispiele für deutsch vortrainierte Modell aus Hugging Face:

- aari1995/German_Semantic_STS_V2
- Sahajtomar/German-semantic
- LSX-UniWue/ModernGBERT_134M
- GottBERT/GottBERT_filtered_base_last

## Inferenz

Es können alle Modelle für die Inferenz genutzt werden, die zusammen mit der [Sentence Transformers Bibliothek](https://sbert.net/index.html) einsetzbar sind. Die Konfiguration erfolgt in `inference_config.ini`:

- In der Sektion `[Model]` wird der Name des Models angegeben (vgl. [Training](#Trainin)).
- Die Sektion `[Data]` definiert die Pfade für das Lesen der Testdaten für die Prototypenbildung und die Pfade für das Sichern bzw. Lesen der berechneten Prototypen und das Schreiben der Resultate der Inferenz. **Vorsicht**: Unterverzeichnisse werden **nicht** automatisch angelegt.
- `enforce_proto_rebuild`: Wenn nicht auf `0` gesetzt, werden die Prototypen auch dann neu berechnet, wenn Sie entsprechend `proto_data_path` bereits existieren (andernfalls würden sie geladen und nicht neu berechnet).

Die Inferenz mit vorberechneten Prototypen kann auf der CPU ausgeführt werden: Im Test ca. 8 Klassifikationen pro Sekunde (mit Persistenz in Textdatei). Getestete Konfiguration: Lenovo P14 mit AMD Ryzen 7 Pro 7840U, Python 3.13.14, Sentence-Transformers 5.6.0, Model: aari1995/German_Semantic_STS_V2 mit Projektion auf 256 Komponenten.

### Ausgabeformat

Die Ergebnisse der Inferenz werden in einer CSV-Datei (Spaltentrenner: Tab) zeilenweise pro überprüftem Beleg gespeichert. Format einer Zeile (vgl. `inference_pipeline.py`):

| Spalten | Inhalt                                                       |
| ------- | ------------------------------------------------------------ |
| 1       | Bedeutung (Sample)                                           |
| 2       | Sachgruppennummer (Sample)                                   |
| 3       | Beschreibung der Sample-Sachgruppe                           |
| 4       | Sachgruppennummer (Inferenz)                                 |
| 5       | Score der Inferenz                                           |
| 6       | Beschreibung der Inferenz-Sachgruppe                         |
| 7       | Referenz-Sachgruppe in den Top 3 der Inferenz (**T**rue / **F**alse) |
| 8       | Referenz-Sachgruppe in den Top 5                             |
| 9       | Referenz-Sachgruppe in den Top 10                            |
| 10      | Referenz-Sachgruppe in den Top 20                            |
| 11      | Referenz-Sachgruppe in den Top 50                            |
| 12 - 21 | Top 10 der Inferenz-Sachgruppen (absteigender Score)         |
| 22 - 31 | Beschreibung der Top 10                                      |

## Daten

Im Repository sind unter ./data Trainingsdatensätze sowie Testdatensätze abgelegt (Goldstandard und 80/20-Splits). 
Trainings- und Testdatensatz enthalten den Goldstandard nicht.

Die Beschreibung der Sachgruppen ist unter ./taxonomie/post abgelegt.