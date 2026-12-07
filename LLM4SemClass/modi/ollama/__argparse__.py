import argparse

parser = argparse.ArgumentParser(description="Ausführen der Zuordnung von Sachgruppen mit Ollama und lokalen Modellen")
parser.add_argument('bedeutungen', default="", type=str, help="Liste von Bedeutungen bzw. Pfad zur Datei mit den Bedeutungen")
parser.add_argument('--sachgruppen', default="", type=str, help="Pfad zur Datei mit den Sachgruppen")
parser.add_argument('--is-file', default=False, action="store_true", help="Gibt an, ob [bedeutungen] eine Datei ist")
parser.add_argument('--model', default="qwen2.5:14b", type=str, help="Modellname")
parser.add_argument('--temperature', default="1", type=float, help="Temperatur für die Generierung")
parser.add_argument('--top-p', default="1", type=float, help="Top-p für die Generierung; Bitte nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument('--top-k', default="5", type=int, help="Top-k für die Generierung; Bitte nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument('-ctx', '--context-length', default=20000, type=int, help="Maximale Kontextlänge")
parser.add_argument('-q', '--quiet', default=False, action="store_true", help="Keine Ausgabe auf der Konsole")
parser.add_argument('--output-dir', default="", type=str, help="Verzeichnis, in dem die Ergebnisse gespeichert werden sollen")
args = vars(parser.parse_args())