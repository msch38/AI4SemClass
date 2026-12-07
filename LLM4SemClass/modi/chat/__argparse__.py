import argparse

parser = argparse.ArgumentParser(description='Chat mit einer der proprietären APIs für eine einzelne Abfrage (mittels Langchain)')
parser.add_argument('bedeutung', default="", type=str, help="Bedeutung, die zugeordnet werden soll")
parser.add_argument('--sachgruppen', default="", type=str, help="Datei zu den Sachgruppen")
parser.add_argument('--model', default="gpt-4.1", type=str, help="Modellname")
parser.add_argument('--temperature', default=1, type=float, help="Temperatur für die Generierung")
parser.add_argument("--top-p", default=1, type=float, help="Top-p für die Generierung; Bitte nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")
parser.add_argument("--top-k", default=50, type=int, help="Top-k für die Generierung; Bitte nur einen der Werte 'temperature', 'top_p', 'top_k' verwenden und die anderen auskommentieren!")

args = vars(parser.parse_args())